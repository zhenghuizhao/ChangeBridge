import torch
import torch.nn.functional as F
from tqdm.autonotebook import tqdm

from models.ChangeBridge.bridges.BrownianBridgeModel import BrownianBridgeModel
from models.autoencoders.vqgan.vqgan import VQModel


def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode"""
    return self


class LatentBrownianBridgeModel(BrownianBridgeModel):
    # Latent Brownian Bridge Model
    def __init__(self, model_config):
        # LatentBrownianBridgeModel initialization
        super().__init__(model_config)

        self.first_stage_type = getattr(model_config, 'first_stage_type', 'vqgan').lower()
        if self.first_stage_type == 'vqgan':
            self.vqgan = VQModel(**vars(model_config.VQGAN.params)).eval()
            self.vqgan.train = disabled_train
            for param in self.vqgan.parameters():
                param.requires_grad = False
            print(f"load vqgan from {model_config.VQGAN.params.ckpt_path}")
        elif self.first_stage_type == 'autoencoder_kl':
            if getattr(model_config, 'normalize_latent', False):
                raise ValueError('KL-f8 uses its checkpoint scaling_factor; normalize_latent must be false')
            if getattr(model_config, 'latent_before_quant_conv', False):
                raise ValueError('KL-f8 requires the full posterior encoder; latent_before_quant_conv must be false')
            if self.condition_key != 'nocond':
                raise ValueError('KL-f8 currently supports the nocond/A-latent concatenation route')
            if (self.image_size, self.channels, self.denoise_fn.out_channels) != (32, 8, 4):
                raise ValueError('KL-f8 for 256 RGB requires image_size=32, in_channels=8, out_channels=4')
            from models.autoencoders.kl_f8 import FrozenAutoencoderKL
            self.autoencoder_kl = FrozenAutoencoderKL(**vars(model_config.AutoencoderKL.params))
            print(f"[KL first stage] {self.autoencoder_kl.load_report}")
        else:
            raise ValueError(f'Unknown first_stage_type: {self.first_stage_type}')

        # Condition Stage Model
        if self.condition_key == 'nocond':
            self.cond_stage_model = None
        elif self.condition_key == 'first_stage':
            self.cond_stage_model = self.vqgan
        self.use_text = getattr(model_config, 'use_text', False)
        if self.use_text:
            import open_clip
            self.clip, _, _ = open_clip.create_model_and_transforms(
                model_config.CLIP.model_name,
                pretrained=model_config.CLIP.ckpt_path, device='cpu')
            self.clip.eval().requires_grad_(False)
            self.tokenizer = open_clip.get_tokenizer(model_config.CLIP.model_name)

    def train(self, mode=True):
        # Train
        super().train(mode)
        if self.first_stage_type == 'autoencoder_kl':
            self.autoencoder_kl.eval()
        if self.use_text:
            self.clip.eval()
        return self

    @torch.no_grad()
    def encode_text_context(self, captions, batch_size, device=None):
        # Encode text context
        if not self.use_text:
            return None
        if captions is None or len(captions) != batch_size:
            raise ValueError("Text mode requires one caption per image.")
        if any(not isinstance(c, str) or not c.strip() for c in captions):
            raise ValueError("Missing caption: check the JSON filename mapping.")
        tokens = self.tokenizer(list(captions)).to(next(self.clip.parameters()).device)
        # One pooled CLIP token per image; ImageA remains the concat condition.
        # The existing SpatialTransformer expects context in BCHW form.
        features = self.clip.encode_text(tokens).float().unsqueeze(-1).unsqueeze(-1)
        if features.shape[1] != self.text_context_dim:
            raise ValueError("CLIP embedding width does not match context_dim")
        return features.to(device) if device is not None else features

    def prepare_spatial_context(self, control, image, layout=None):
        """Resize categorical RGB control without encoding it through the VAE.

        A latent remains ``context``. This separate, persistent condition is the
        dataset's spatial label/control and is present at every diffusion step.
        Old configurations (zero spatial channels) retain their original route.
        """
        if not self.spatial_condition_channels:
            return None
        if control is None or not torch.is_tensor(control):
            raise ValueError('Explicit spatial conditioning requires a control tensor')
        if not torch.is_tensor(image) or image.ndim != 4:
            raise ValueError('The spatial control reference image must be BCHW')
        expected = (image.shape[0], self.spatial_condition_channels, *image.shape[-2:])
        if control.ndim != 4 or tuple(control.shape) != expected:
            raise ValueError('control must be BCHW RGB with the same batch and image dimensions')
        if not control.is_floating_point() or not torch.isfinite(control).all():
            raise ValueError('control must contain finite floating categorical RGB values')
        # Preserve arbitrary RGB palettes, including the text branch's cond/
        # images. Range validation cannot infer a caller's normalization convention.
        if torch.any(control < -1) or torch.any(control > 1):
            raise ValueError('control must use normalized RGB values in [-1,1]; check label scaling')
        return F.interpolate(control.detach().to(device=image.device, dtype=torch.float32),
                             size=(self.image_size, self.image_size), mode='nearest')

    def forward(self, x0, y, context=None, text_raw=None, control=None, layout=None):
        # x0 is ImageB (target); y is composed (source).
        spatial_context = self.prepare_spatial_context(control, y, layout=layout)
        with torch.no_grad():
            x0_latent = self.encode(x0, cond=False)
            y_latent = self.encode(y, cond=True)
            context_latent = self.encode(context, cond=True) if context is not None else None
        return super().forward(x0_latent.detach(), y_latent.detach(), context_latent,
                               text_context=self.encode_text_context(text_raw, x0.shape[0], x0_latent.device),
                               spatial_context=spatial_context)

    @torch.no_grad()
    def encode(self, x, cond=True, normalize=None):
        # Encode
        normalize = self.model_config.normalize_latent if normalize is None else normalize
        if self.first_stage_type == 'autoencoder_kl':
            if normalize:
                raise ValueError('KL-f8 uses checkpoint scaling, not per-domain latent normalization')
            return self.autoencoder_kl.encode(x)
        model = self.vqgan
        x_latent = model.encoder(x)
        if not self.model_config.latent_before_quant_conv:
            x_latent = model.quant_conv(x_latent)
        if normalize:
            if cond:
                x_latent = (x_latent - self.cond_latent_mean) / self.cond_latent_std
            else:
                x_latent = (x_latent - self.ori_latent_mean) / self.ori_latent_std
        return x_latent

    @torch.no_grad()
    def decode(self, x_latent, cond=True, normalize=None):
        # Decode
        normalize = self.model_config.normalize_latent if normalize is None else normalize
        if self.first_stage_type == 'autoencoder_kl':
            if normalize:
                raise ValueError('KL-f8 uses checkpoint scaling, not per-domain latent normalization')
            return self.autoencoder_kl.decode(x_latent)
        if normalize:
            if cond:
                x_latent = x_latent * self.cond_latent_std + self.cond_latent_mean
            else:
                x_latent = x_latent * self.ori_latent_std + self.ori_latent_mean
        model = self.vqgan
        if self.model_config.latent_before_quant_conv:
            x_latent = model.quant_conv(x_latent)
        x_latent_quant, loss, _ = model.quantize(x_latent)
        out = model.decode(x_latent_quant)
        return out

    @torch.no_grad()
    def sample(self, x0, context=None, clip_denoised=False, sample_mid_step=False,
               text_raw=None, control=None, layout=None):
        # Sample
        spatial_context = self.prepare_spatial_context(control, x0, layout=layout)
        x0_latent = self.encode(x0, cond=True)
        text_context = self.encode_text_context(text_raw, x0.shape[0], x0_latent.device)
        context_latent = self.encode(context, cond=True) if context is not None else None
        if sample_mid_step:
            temp, one_step_temp = self.p_sample_loop(y=x0_latent,
                                                     context=context_latent,
                                                     clip_denoised=clip_denoised,
                                                     sample_mid_step=sample_mid_step, text_context=text_context,
                                                     spatial_context=spatial_context)
            out_samples = []
            for i in tqdm(range(len(temp)), initial=0, desc="save output sample mid steps", dynamic_ncols=True,
                          smoothing=0.01):
                with torch.no_grad():
                    out = self.decode(temp[i].detach(), cond=False)
                out_samples.append(out.to('cpu'))

            one_step_samples = []
            for i in tqdm(range(len(one_step_temp)), initial=0, desc="save one step sample mid steps",
                          dynamic_ncols=True,
                          smoothing=0.01):
                with torch.no_grad():
                    out = self.decode(one_step_temp[i].detach(), cond=False)
                one_step_samples.append(out.to('cpu'))
            return out_samples, one_step_samples
        else:
            temp = self.p_sample_loop(y=x0_latent,
                                      context=context_latent,
                                      clip_denoised=clip_denoised,
                                      sample_mid_step=sample_mid_step, text_context=text_context,
                                      spatial_context=spatial_context)
            x_latent = temp
            out = self.decode(x_latent, cond=False)
            return out






