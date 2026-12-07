from inspect import isfunction

import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from tqdm.autonotebook import tqdm
import numpy as np

from models.ChangeBridge import DEFAULT_CONDITION_KEY, build_denoiser


def extract(a, t, x_shape):
    # Per-sample schedule values
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def default(val, d):
    # Fallback value
    if val is not None:
        return val
    return d() if isfunction(d) else d


class BrownianBridgeModel(nn.Module):
    # Brownian Bridge Model
    def __init__(self, model_config):
        # BrownianBridgeModel initialization
        super().__init__()
        self.model_config = model_config
        # model hyperparameters
        model_params = model_config.BB.params
        self.num_timesteps = model_params.num_timesteps
        self.mt_type = model_params.mt_type
        self.max_var = getattr(model_params, "max_var", 1)
        self.eta = getattr(model_params, "eta", 1)
        self.skip_sample = model_params.skip_sample
        self.sample_type = model_params.sample_type
        self.sample_step = model_params.sample_step
        self.steps = None
        self.register_schedule()

        # loss and objective
        self.loss_type = model_params.loss_type
        self.objective = model_params.objective

        # Existing configs default to U-Net; DiT has its own parameter namespace.
        self.denoiser_type = getattr(model_params, 'denoiser_type', 'unet').lower()
        self.denoise_fn, backbone_params = build_denoiser(model_params)
        self.image_size = backbone_params.image_size
        self.channels = backbone_params.in_channels
        self.condition_key = getattr(backbone_params, 'condition_key', DEFAULT_CONDITION_KEY)
        if self.condition_key not in ('nocond', 'first_stage'):
            raise ValueError(f"Unsupported condition_key: {self.condition_key}")
        self.spatial_condition_channels = getattr(backbone_params, 'spatial_condition_channels', 0)
        self.text_context_dim = getattr(backbone_params, 'context_dim', None)
        if getattr(model_config, 'use_text', False) and self.text_context_dim is None:
            raise ValueError('Text mode requires a backbone context_dim')

    def register_schedule(self):
        # Register schedule
        T = self.num_timesteps
        if not isinstance(T, int) or isinstance(T, bool) or T < 3:
            raise ValueError('num_timesteps must be an integer >= 3')
        if (not isinstance(self.sample_step, int) or isinstance(self.sample_step, bool)
                or not 3 <= self.sample_step <= T):
            raise ValueError('sample_step must be an integer in [3, num_timesteps]')

        if self.mt_type == "linear":
            m_min, m_max = 0.001, 0.999
            m_t = np.linspace(m_min, m_max, T)
        elif self.mt_type == "sin":
            m_t = 1.0075 ** np.linspace(0, T, T)
            m_t = m_t / m_t[-1]
            m_t[-1] = 0.999
        else:
            raise NotImplementedError
        m_tminus = np.append(0, m_t[:-1])

        variance_t = 2. * (m_t - m_t ** 2) * self.max_var
        variance_tminus = np.append(0., variance_t[:-1])
        variance_t_tminus = variance_t - variance_tminus * ((1. - m_t) / (1. - m_tminus)) ** 2
        posterior_variance_t = variance_t_tminus * variance_tminus / variance_t

        to_torch = partial(torch.tensor, dtype=torch.float32)
        self.register_buffer('m_t', to_torch(m_t))
        self.register_buffer('m_tminus', to_torch(m_tminus))
        self.register_buffer('variance_t', to_torch(variance_t))
        self.register_buffer('variance_tminus', to_torch(variance_tminus))
        self.register_buffer('variance_t_tminus', to_torch(variance_t_tminus))
        self.register_buffer('posterior_variance_t', to_torch(posterior_variance_t))

        if self.skip_sample:
            if self.sample_type == 'linear':
                # Preserve the historical linear sequence, including the default
                # 1000-training-step / 200-sampling-step configuration.
                midsteps = torch.arange(self.num_timesteps - 1, 1,
                                        step=-((self.num_timesteps - 1) / (self.sample_step - 2))).long()
                self.steps = torch.cat((midsteps, torch.Tensor([1, 0]).long()), dim=0)
            elif self.sample_type == 'cosine':
                # Schedules index buffers of length T, whose last valid index is
                # T-1. Quantization can merge adjacent cosine points, so the
                # effective number of reverse steps may be below sample_step.
                angles = np.linspace(0., np.pi, num=self.sample_step)
                steps = np.rint((np.cos(angles) + 1.) * 0.5 * (T - 1)).astype(np.int64)
                self.steps = torch.unique_consecutive(torch.from_numpy(steps))
                if (self.steps[0] != T - 1 or self.steps[-1] != 0
                        or not torch.all(self.steps[:-1] > self.steps[1:])):
                    raise RuntimeError('Cosine sampling schedule must descend from T-1 to 0')
            else:
                raise ValueError('sample_type must be linear or cosine when skip_sample is enabled')
        else:
            self.steps = torch.arange(self.num_timesteps-1, -1, -1)
        self.effective_sample_steps = len(self.steps)

    def initialize_trainable_weights(self, weight_init):
        """Initialize newly trained modules without touching pretrained encoders."""
        # DiT initializes itself, including adaLN-Zero and the zero output head.
        if self.denoiser_type == 'unet':
            self.denoise_fn.apply(weight_init)
            # The new condition branch starts as an exact no-op. Generic Conv2d
            # initialization must not overwrite its zero initialization.
            self.denoise_fn.reset_spatial_condition()
        return self

    def apply(self, weight_init):
        """Compatibility alias for callers using the historical initialization API."""
        return self.initialize_trainable_weights(weight_init)

    def get_parameters(self):
        # Get parameters
        return self.denoise_fn.parameters()

    def forward(self, x0, y, context=None, text_context=None, spatial_context=None):
        # BBDM convention: x0 is ImageB (target); y is composed (source).
        if context is None and self.condition_key != "nocond":
            context = y
        b, c, h, w, device, img_size, = *x0.shape, x0.device, self.image_size
        assert h == img_size and w == img_size, f'height and width of image must be {img_size}'
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self.p_losses(x0, y, context, t, text_context=text_context,
                             spatial_context=spatial_context)

    def p_losses(self, x0, y, context, t, noise=None, text_context=None, spatial_context=None):
        """
        model loss
        :param x0: encoded x_ori, E(x_ori) = x0
        :param y: encoded y_ori, E(y_ori) = y
        :param y_ori: original source domain image
        :param t: timestep
        :param noise: Standard Gaussian Noise
        :return: loss
        """
        b, c, h, w = x0.shape
        noise = default(noise, lambda: torch.randn_like(x0))

        x_t, objective = self.q_sample(x0, y, t, noise)
        image_context = y if context is None else context
        objective_recon = self.denoise_fn(x_t, timesteps=t, image_context=image_context,
                                          text_context=text_context, spatial_context=spatial_context)

        if self.loss_type == 'l1':
            recloss = (objective - objective_recon).abs().mean()
        elif self.loss_type == 'l2':
            recloss = F.mse_loss(objective, objective_recon)
        else:
            raise NotImplementedError()

        x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon)
        log_dict = {
            "loss": recloss,
            "x0_recon": x0_recon
        }
        return recloss, log_dict

    def q_sample(self, x0, y, t, noise=None):
        # Forward diffusion step
        noise = default(noise, lambda: torch.randn_like(x0))
        m_t = extract(self.m_t, t, x0.shape)
        var_t = extract(self.variance_t, t, x0.shape)
        sigma_t = torch.sqrt(var_t)

        if self.objective == 'grad':
            objective = m_t * (y - x0) + sigma_t * noise
        elif self.objective == 'noise':
            objective = noise
        elif self.objective == 'ysubx':
            objective = y - x0
        else:
            raise NotImplementedError()

        return (
            (1. - m_t) * x0 + m_t * y + sigma_t * noise,
            objective
        )

    def predict_x0_from_objective(self, x_t, y, t, objective_recon):
        # Predict x0 from objective
        if self.objective == 'grad':
            x0_recon = x_t - objective_recon
        elif self.objective == 'noise':
            m_t = extract(self.m_t, t, x_t.shape)
            var_t = extract(self.variance_t, t, x_t.shape)
            sigma_t = torch.sqrt(var_t)
            x0_recon = (x_t - m_t * y - sigma_t * objective_recon) / (1. - m_t)
        elif self.objective == 'ysubx':
            x0_recon = y - objective_recon
        else:
            raise NotImplementedError
        return x0_recon

    @torch.no_grad()
    def q_sample_loop(self, x0, y):
        # Q sample loop
        imgs = [x0]
        for i in tqdm(range(self.num_timesteps), desc='q sampling loop', total=self.num_timesteps):
            t = torch.full((y.shape[0],), i, device=x0.device, dtype=torch.long)
            img, _ = self.q_sample(x0, y, t)
            imgs.append(img)
        return imgs

    @torch.no_grad()
    def p_sample(self, x_t, y, context, i, clip_denoised=False, text_context=None, spatial_context=None):
        # Reverse diffusion step
        b, *_, device = *x_t.shape, x_t.device
        if self.steps[i] == 0:
            t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
            image_context = y if context is None else context
            objective_recon = self.denoise_fn(x_t, timesteps=t, image_context=image_context,
                                              text_context=text_context, spatial_context=spatial_context)
            x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon=objective_recon)
            if clip_denoised:
                x0_recon.clamp_(-1., 1.)
            return x0_recon, x0_recon
        else:
            t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
            n_t = torch.full((x_t.shape[0],), self.steps[i+1], device=x_t.device, dtype=torch.long)

            image_context = y if context is None else context
            objective_recon = self.denoise_fn(x_t, timesteps=t, image_context=image_context,
                                              text_context=text_context, spatial_context=spatial_context)
            x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon=objective_recon)
            if clip_denoised:
                x0_recon.clamp_(-1., 1.)

            m_t = extract(self.m_t, t, x_t.shape)
            m_nt = extract(self.m_t, n_t, x_t.shape)
            var_t = extract(self.variance_t, t, x_t.shape)
            var_nt = extract(self.variance_t, n_t, x_t.shape)
            sigma2_t = (var_t - var_nt * (1. - m_t) ** 2 / (1. - m_nt) ** 2) * var_nt / var_t
            sigma_t = torch.sqrt(sigma2_t) * self.eta

            noise = torch.randn_like(x_t)
            x_tminus_mean = (1. - m_nt) * x0_recon + m_nt * y + torch.sqrt((var_nt - sigma2_t) / var_t) * \
                            (x_t - (1. - m_t) * x0_recon - m_t * y)

            return x_tminus_mean + sigma_t * noise, x0_recon

    @torch.no_grad()
    def p_sample_loop(self, y, context=None, clip_denoised=True, sample_mid_step=False,
                      text_context=None, spatial_context=None):
        # P sample loop
        if context is None and self.condition_key != "nocond":
            context = y

        if sample_mid_step:
            imgs, one_step_imgs = [y], []
            for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
                img, x0_recon = self.p_sample(x_t=imgs[-1], y=y, context=context, i=i,
                                              clip_denoised=clip_denoised, text_context=text_context,
                                              spatial_context=spatial_context)
                imgs.append(img)
                one_step_imgs.append(x0_recon)
            return imgs, one_step_imgs
        else:
            img = y
            for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
                img, _ = self.p_sample(x_t=img, y=y, context=context, i=i,
                                       clip_denoised=clip_denoised, text_context=text_context,
                                       spatial_context=spatial_context)
            return img

    @torch.no_grad()
    def sample(self, y, context=None, clip_denoised=True, sample_mid_step=False,
               text_context=None, spatial_context=None):
        # Sample
        return self.p_sample_loop(y, context, clip_denoised, sample_mid_step,
                                  text_context=text_context, spatial_context=spatial_context)

