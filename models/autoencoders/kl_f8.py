"""Frozen KL-f8 first stage for the four-channel DiT latent space."""
import math
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn


class FrozenAutoencoderKL(nn.Module):
    """Load a self-contained config/state_dict export without changing its weights.

    Paired ChangeBridge images use posterior means, so encoding an image twice
    does not add independent posterior noise to the source and target endpoints.
    Scaling is applied exactly once at the diffusion boundary.
    """

    latent_channels = 4
    downsample_factor = 8

    def __init__(self, ckpt_path, posterior="mean"):
        # FrozenAutoencoderKL initialization
        super().__init__()
        if posterior != "mean":
            raise ValueError("KL ChangeBridge requires posterior='mean' for deterministic paired encoding")
        path = Path(ckpt_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"AutoencoderKL checkpoint not found: {path}")
        checkpoint = torch.load(str(path), map_location="cpu")
        if not isinstance(checkpoint, Mapping):
            raise ValueError("AutoencoderKL checkpoint must contain config and state_dict")
        config, state = checkpoint.get("config"), checkpoint.get("state_dict")
        if not isinstance(config, Mapping) or not isinstance(state, Mapping) or not state:
            raise ValueError("AutoencoderKL checkpoint requires nonempty config and state_dict mappings")
        if config.get("_class_name") != "AutoencoderKL":
            raise ValueError("Checkpoint is not an AutoencoderKL export")
        if (config.get("in_channels"), config.get("out_channels"), config.get("latent_channels")) != (3, 3, 4):
            raise ValueError("DiT KL-f8 requires RGB input/output and four latent channels")
        if not (len(config.get("block_out_channels", [])) ==
                len(config.get("down_block_types", [])) ==
                len(config.get("up_block_types", [])) == 4):
            raise ValueError("DiT KL-f8 requires four encoder/decoder stages (8x spatial compression)")
        scale = config.get("scaling_factor")
        if isinstance(scale, bool) or not isinstance(scale, (float, int)) or not math.isfinite(scale):
            raise ValueError("AutoencoderKL config requires a finite scaling_factor")
        if scale <= 0 or not math.isclose(scale, 0.18215, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("This DiT KL-f8 configuration requires scaling_factor=0.18215")
        if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all().item()
               for value in state.values()):
            raise ValueError("AutoencoderKL state_dict contains non-tensor or non-finite values")

        # Keep diffusers optional for all existing VQGAN/U-Net configurations.
        from diffusers import AutoencoderKL
        self.vae = AutoencoderKL.from_config(dict(config)).float()
        self.vae.load_state_dict(state, strict=True)
        self.scaling_factor = float(scale)
        self.posterior = posterior
        self.requires_grad_(False)
        self.train(False)
        self.load_report = {
            "source_path": str(path.resolve()),
            "architecture": "AutoencoderKL/KL-f8",
            "latent_shape_at_256": [4, 32, 32],
            "scaling_factor": self.scaling_factor,
            "posterior": posterior,
            "tensor_count": len(state),
            "strict_load": True,
            "frozen": True,
        }

    def train(self, mode=True):
        # Calling train() on the enclosing diffusion model must not unfreeze
        # the first stage or enable any training-only first-stage behavior.
        super().train(False)
        self.requires_grad_(False)
        return self

    def _check_fp32(self):
        # Check fp32
        if next(self.vae.parameters()).dtype != torch.float32:
            raise ValueError("Frozen AutoencoderKL weights must remain FP32")

    @torch.no_grad()
    def encode(self, image):
        # Encode
        if image.ndim != 4 or image.shape[1] != 3 or any(size % 8 for size in image.shape[-2:]):
            raise ValueError("AutoencoderKL encode expects BCHW RGB with height/width divisible by 8")
        self._check_fp32()
        with torch.autocast(device_type=image.device.type, enabled=False):
            latent = self.vae.encode(image.float()).latent_dist.mean * self.scaling_factor
        expected = (image.shape[0], 4, image.shape[2] // 8, image.shape[3] // 8)
        if tuple(latent.shape) != expected:
            raise ValueError(f"KL-f8 encoded shape {tuple(latent.shape)} does not match {expected}")
        return latent

    @torch.no_grad()
    def decode(self, latent):
        # Decode
        if latent.ndim != 4 or latent.shape[1] != 4:
            raise ValueError("AutoencoderKL decode expects BCHW with four latent channels")
        self._check_fp32()
        with torch.autocast(device_type=latent.device.type, enabled=False):
            image = self.vae.decode(latent.float() / self.scaling_factor).sample
        expected = (latent.shape[0], 3, latent.shape[2] * 8, latent.shape[3] * 8)
        if tuple(image.shape) != expected:
            raise ValueError(f"KL-f8 decoded shape {tuple(image.shape)} does not match {expected}")
        return image

    @torch.no_grad()
    def forward(self, image):
        # FrozenAutoencoderKL forward pass
        return self.decode(self.encode(image))
