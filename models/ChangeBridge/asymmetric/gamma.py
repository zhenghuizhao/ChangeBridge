"""Shared layout gamma process for U-Net and DiT backbones."""
import math
import torch
import torch.nn.functional as F
from models.ChangeBridge.bridges.LatentBrownianBridgeModel import LatentBrownianBridgeModel
from models.ChangeBridge.asymmetric.math import forward_bridge, reverse_posterior


class GammaBridge(LatentBrownianBridgeModel):
    """Backbone-independent gamma map, diffusion, sampling and load guards."""

    def __init__(self, config):
        # GammaBridge initialization
        kind = getattr(config.BB.params, 'denoiser_type', 'unet').lower()
        if kind not in ('unet', 'dit'):
            raise ValueError(f'Unknown denoiser_type: {kind}')
        if kind == 'dit':
            if getattr(config, 'first_stage_type', None) != 'autoencoder_kl':
                raise ValueError('Gamma DiT requires paired KL-f8, not VQGAN-f4')
            fg, bg = self._gamma_rates(config)
        # Build the original model once. No extra nn.Module layer is introduced.
        super().__init__(config)
        if kind == 'unet':
            if self.denoiser_type != 'unet' or self.objective != 'grad':
                raise ValueError('Paper gamma experiment supports U-Net/grad only')
            if self.spatial_condition_channels != 3 or self.loss_type != 'l1' or self.eta != 1:
                raise ValueError('Require spatial channels=3, L1 and eta=1')
            fg, bg = self._gamma_rates(config)
        else:
            if self.objective != 'grad' or self.loss_type != 'l1' or self.eta != 1:
                raise ValueError('Gamma DiT currently requires grad/L1/eta=1')
            if self.spatial_condition_channels != 3 or (self.image_size, self.channels, self.denoise_fn.out_channels) != (32, 8, 4):
                raise ValueError('Require KL-f8 latents 4x32x32 and three-channel spatial adapter')
            report = self.denoise_fn.pretrained_report
            if not report or report.get('architecture') != 'DiT-XL/2' or report.get('exact_loaded_tensor_count') != 288:
                raise ValueError('Require the verified pretrained DiT-XL/2 backbone transfer')
        self._register_gamma(fg, bg)
        if kind == 'dit':
            self.register_buffer('paper_gamma_dit_version', torch.tensor(1))

    @staticmethod
    def _gamma_rates(config):
        # Gamma rate validation
        fg, bg = float(getattr(config, 'gamma_fg', 1.)), float(getattr(config, 'gamma_bg', .8))
        if fg != 1. or not math.isfinite(bg) or not 0 < bg <= fg:
            raise ValueError('Require foreground gamma=1 and 0 < background gamma <= 1')
        return fg, bg

    def _register_gamma(self, fg, bg):
        # Gamma rates and checkpoint version
        self.register_buffer('gamma_fg', torch.tensor(fg))
        self.register_buffer('gamma_bg', torch.tensor(bg))
        # Distinct key prevents loading the previous quadratic gamma variant.
        self.register_buffer('paper_gamma_boundary_version', torch.tensor(1))
        self._gamma = None

    def load_state_dict(self, state_dict, strict=True):
        # Rates have the same tensor shapes across experiments. Strict PyTorch
        # loading alone would silently overwrite a requested gamma with a saved
        # one. Validate before any ordinary/EMA/model tensor can be changed.
        for name in ('gamma_fg', 'gamma_bg', 'paper_gamma_boundary_version',
                     'paper_gamma_dit_version'):
            expected = getattr(self, name, None)
            actual = state_dict.get(name)
            if expected is None:
                if actual is not None:
                    raise ValueError('Checkpoint belongs to a different gamma backbone: ' + name)
                continue
            if (not torch.is_tensor(actual) or actual.shape != expected.shape
                    or not torch.isfinite(actual).all()
                    or not torch.allclose(actual.detach().cpu().double(),
                                          expected.detach().cpu().double(), rtol=1e-6, atol=0)):
                raise ValueError('Checkpoint gamma/variant differs from configuration: ' + name)
        return super().load_state_dict(state_dict, strict=strict)

    def prepare_spatial_context(self, control, image, layout=None):
        # Spatial conditioning and gamma map
        spatial = super().prepare_spatial_context(control, image)
        branch = getattr(self, 'gamma_branch', 'layout')
        if branch in ('semantic', 'text'):
            if layout is None or layout.shape != control.shape:
                raise ValueError('Expected aligned RGB label for the gamma map')
            background = 1 if branch == 'semantic' else -1
            foreground = (layout != background).any(1, keepdim=True)
            fraction = F.adaptive_avg_pool2d(foreground.float(), spatial.shape[-2:])
            self._gamma = self.gamma_bg + (self.gamma_fg - self.gamma_bg) * fraction
            return spatial
        black = (control == -1).all(1, keepdim=True)
        white = (control == 1).all(1, keepdim=True)
        if not (black | white).all():
            raise ValueError('Require normalized binary RGB layout')
        foreground = F.adaptive_avg_pool2d(white.float(), (self.image_size, self.image_size))
        self._gamma = foreground * self.gamma_fg + (1 - foreground) * self.gamma_bg
        # Gamma_fg=1 is the reference unit; preserve absolute values in [0,1].
        # Repeat channels to use the existing linear spatial adapter. No VQ/log.
        return self._gamma.expand(-1, 3, -1, -1)

    def q_sample(self, x0, y, t, noise=None):
        # Forward diffusion step
        if self._gamma is None:
            raise RuntimeError('Prepare the gamma map before diffusion')
        noise = torch.randn_like(x0) if noise is None else noise
        time = t.to(x0.dtype).reshape(-1, 1, 1, 1) / (self.num_timesteps - 1)
        return forward_bridge(x0, y, time, self._gamma, noise, self.max_var)

    @torch.no_grad()
    def p_sample(self, x_t, y, context, i, clip_denoised=False,
                 text_context=None, spatial_context=None):
        # Reverse diffusion step
        if self._gamma is None:
            raise RuntimeError('Prepare the gamma map before sampling')
        index = int(self.steps[i])
        if index == 0:
            return x_t, x_t
        t = torch.full((x_t.shape[0],), index, device=x_t.device, dtype=torch.long)
        prediction = self.denoise_fn(x_t, timesteps=t,
                                    image_context=y if context is None else context,
                                    spatial_context=spatial_context, text_context=text_context)
        target = x_t - prediction
        if clip_denoised:
            target = target.clamp(-1, 1)
        time = x_t.new_tensor(index / (self.num_timesteps - 1))
        next_time = x_t.new_tensor(int(self.steps[i + 1]) / (self.num_timesteps - 1))
        mean, variance = reverse_posterior(x_t, target, y, time, next_time, self._gamma, self.max_var)
        return mean + variance.sqrt() * torch.randn_like(x_t), target
