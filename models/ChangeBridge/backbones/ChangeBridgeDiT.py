"""Non-asymmetric ChangeBridge DiT with concatenated A latents and adaLN-Zero.

Supports scratch training or explicit ImageNet XL/2 backbone transfer.
The bridge schedule, objective, frozen autoencoder and CLIP belong to the caller.
"""
from collections.abc import Mapping
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.ChangeBridge import DEFAULT_CONDITION_KEY


def _modulate(x, shift, scale):
    # Modulate
    return x * (1 + scale[:, None]) + shift[:, None]


def _position_embedding(grid_size, width):
    # Position embedding
    axis = torch.arange(grid_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    frequencies = 10000 ** (-torch.arange(width // 4, dtype=torch.float32) / (width // 4))
    x = xx.flatten()[:, None] * frequencies
    y = yy.flatten()[:, None] * frequencies
    return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=-1)[None]


class _Block(nn.Module):
    # Conditioned transformer block
    def __init__(self, width, heads, mlp_ratio):
        # _Block initialization
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, int(width * mlp_ratio)),
                                 nn.GELU(approximate='tanh'),
                                 nn.Linear(int(width * mlp_ratio), width))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, x, condition):
        # _Block forward pass
        sa, ca, ga, sm, cm, gm = self.modulation(condition).chunk(6, dim=-1)
        query = _modulate(self.norm1(x), sa, ca)
        x = x + ga[:, None] * self.attention(query, query, query, need_weights=False)[0]
        return x + gm[:, None] * self.mlp(_modulate(self.norm2(x), sm, cm))


class ChangeBridgeDiT(nn.Module):
    # Change Bridge DiT
    def __init__(self, image_size=64, in_channels=6, out_channels=3,
                 patch_size=4, hidden_size=384, depth=12, num_heads=6,
                 mlp_ratio=4.0, context_dim=None, condition_key=DEFAULT_CONDITION_KEY,
                 pretrained_input_channels=None, pretrained_path=None,
                 gradient_checkpointing=False, spatial_condition_channels=0):
        # ChangeBridgeDiT initialization
        super().__init__()
        if (not isinstance(spatial_condition_channels, int) or isinstance(spatial_condition_channels, bool)
                or spatial_condition_channels not in (0, 3)):
            raise ValueError('spatial_condition_channels must be 0 (legacy) or 3 (RGB)')
        if condition_key != 'nocond':
            raise ValueError('Non-asy DiT supports the current nocond/A-latent route only')
        if image_size <= 0 or patch_size <= 0 or image_size % patch_size:
            raise ValueError('image_size must be positive and divisible by patch_size')
        if hidden_size <= 0 or num_heads <= 0 or hidden_size % 4 or hidden_size % num_heads:
            raise ValueError('hidden_size must be divisible by 4 and num_heads')
        if depth < 1 or mlp_ratio <= 0 or in_channels != 2 * out_channels or out_channels < 1:
            raise ValueError('Require positive depth/ratio and input channels = 2 * output channels')
        if context_dim is not None and context_dim <= 0:
            raise ValueError('context_dim must be positive or None')
        if pretrained_input_channels not in (None, 4):
            raise ValueError('Only the official four-channel pretrained input is supported')
        if pretrained_path is not None and pretrained_input_channels != 4:
            raise ValueError('Pretrained XL/2 requires pretrained_input_channels: 4')
        self.image_size, self.patch_size = image_size, patch_size
        self.out_channels, self.context_dim = out_channels, context_dim
        self.hidden_size, self.num_heads, self.mlp_ratio = hidden_size, num_heads, mlp_ratio
        self.gradient_checkpointing = gradient_checkpointing
        self.spatial_condition_channels = spatial_condition_channels
        self.input_adapter_initialization = None
        self.input_adapter = (nn.Conv2d(in_channels, pretrained_input_channels, 1)
                              if pretrained_input_channels else None)
        self.patch_embed = nn.Conv2d(pretrained_input_channels or in_channels, hidden_size,
                                     patch_size, stride=patch_size)
        self.register_buffer('condition_offset', torch.zeros(hidden_size) if pretrained_input_channels else None)
        self.register_buffer('pos_embed', _position_embedding(image_size // patch_size, hidden_size))
        self.time_mlp = nn.Sequential(nn.Linear(256, hidden_size), nn.SiLU(),
                                      nn.Linear(hidden_size, hidden_size))
        self.text_projection = nn.Linear(context_dim, hidden_size) if context_dim else None
        self.blocks = nn.ModuleList([_Block(hidden_size, num_heads, mlp_ratio) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.output = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.spatial_patch_embed = (nn.Conv2d(spatial_condition_channels, hidden_size,
                                             patch_size, stride=patch_size)
                                    if spatial_condition_channels else None)
        self.initialize_weights()
        self.pretrained_report = None
        if pretrained_path is not None:
            self.pretrained_report = load_official_dit(self, pretrained_path)
            print('[DiT pretrained]', self.pretrained_report)

    def initialize_weights(self):
        # Initialize weights
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight)
                nn.init.zeros_(module.in_proj_bias)
        nn.init.xavier_uniform_(self.patch_embed.weight.flatten(1))
        nn.init.zeros_(self.patch_embed.bias)
        if self.input_adapter is not None:
            if self.out_channels == self.input_adapter.out_channels:
                # [x_t, z_A] -> x_t initially: preserve the pretrained KL input
                # coordinates while allowing the A-conditioning weights to learn.
                with torch.no_grad():
                    self.input_adapter.weight.zero_()
                    self.input_adapter.weight[:, :self.out_channels, 0, 0].copy_(
                        torch.eye(self.out_channels, device=self.input_adapter.weight.device,
                                  dtype=self.input_adapter.weight.dtype))
                self.input_adapter_initialization = 'identity_target_zero_condition'
            else:
                # Legacy VQGAN-f4 transfer uses three-channel latents.
                nn.init.xavier_uniform_(self.input_adapter.weight.flatten(1))
                self.input_adapter_initialization = 'xavier_channel_projection'
            nn.init.zeros_(self.input_adapter.bias)
            if self.text_projection is not None:
                nn.init.zeros_(self.text_projection.weight)
                nn.init.zeros_(self.text_projection.bias)
        for layer in (self.time_mlp[0], self.time_mlp[2]):
            nn.init.normal_(layer.weight, std=0.02)
        for layer in [block.modulation[-1] for block in self.blocks] + [self.final_modulation[-1], self.output]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        if self.spatial_patch_embed is not None:
            nn.init.zeros_(self.spatial_patch_embed.weight)
            nn.init.zeros_(self.spatial_patch_embed.bias)

    def forward(self, x, timesteps, image_context=None, text_context=None, control=None,
                spatial_context=None):
        # Support older non-asy callers where control actually means z_A.
        if image_context is not None and control is not None:
            raise ValueError('Specify image_context or legacy control, not both')
        image_context = image_context if image_context is not None else control
        if x.ndim != 4 or tuple(x.shape[1:]) != (self.out_channels, self.image_size, self.image_size):
            raise ValueError('Unexpected noisy latent shape')
        if image_context is None or image_context.shape != x.shape:
            raise ValueError('image_context must be the A latent with the same shape as x')
        if timesteps is None or timesteps.shape != (x.shape[0],):
            raise ValueError('Require one timestep per batch sample')
        if self.spatial_condition_channels:
            expected = (x.shape[0], self.spatial_condition_channels, self.image_size, self.image_size)
            if not torch.is_tensor(spatial_context) or tuple(spatial_context.shape) != expected:
                raise ValueError('spatial_context must be RGB control at the noisy latent resolution')
            if not spatial_context.is_floating_point() or not torch.isfinite(spatial_context).all():
                raise ValueError('spatial_context must contain finite floating RGB values')
            if torch.any(spatial_context < -1) or torch.any(spatial_context > 1):
                raise ValueError('spatial_context must use normalized RGB values in [-1,1]')
            if spatial_context.device != x.device:
                raise ValueError('spatial_context and noisy latent must be on the same device')
        elif spatial_context is not None:
            raise ValueError('spatial_context supplied to a legacy model without spatial conditioning')
        frequencies = torch.exp(-math.log(10000) * torch.arange(128, device=x.device).float() / 128)
        angles = timesteps.float()[:, None] * frequencies
        condition = self.time_mlp(torch.cat((angles.cos(), angles.sin()), dim=-1).to(x.dtype))
        if self.condition_offset is not None:
            condition = condition + self.condition_offset.to(condition.dtype)
        if self.text_projection is not None:
            if text_context is None:
                raise ValueError('Text DiT requires CLIP text_context')
            if text_context.ndim == 4 and text_context.shape[2:] == (1, 1):
                text_context = text_context[:, :, 0, 0]
            if text_context.shape != (x.shape[0], self.context_dim):
                raise ValueError('Expected pooled CLIP features [B, context_dim] or [B, context_dim, 1, 1]')
            condition = condition + self.text_projection(text_context.to(dtype=x.dtype, device=x.device))
        elif text_context is not None:
            raise ValueError('Text supplied to a non-text DiT')
        image_input = torch.cat((x, image_context), dim=1)
        if self.input_adapter is not None:
            image_input = self.input_adapter(image_input)
        tokens = self.patch_embed(image_input).flatten(2).transpose(1, 2)
        if self.spatial_patch_embed is not None:
            tokens = tokens + self.spatial_patch_embed(spatial_context.to(dtype=image_input.dtype)).flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed.to(tokens.dtype)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, condition)
            else:
                tokens = block(tokens, condition)
        shift, scale = self.final_modulation(condition).chunk(2, dim=-1)
        patches = self.output(_modulate(self.final_norm(tokens), shift, scale))
        batch = x.shape[0]
        grid, patch = self.image_size // self.patch_size, self.patch_size
        patches = patches.reshape(batch, grid, grid, patch, patch, self.out_channels)
        return patches.permute(0, 5, 1, 3, 2, 4).reshape(batch, self.out_channels, self.image_size, self.image_size)


def _unwrap(checkpoint):
    # Checkpoint tensor mapping
    if not isinstance(checkpoint, Mapping):
        raise ValueError('Pretrained checkpoint must be a state dictionary or a supported wrapper')
    wrappers = [key for key in ('model', 'ema', 'state_dict')
                if key in checkpoint and isinstance(checkpoint[key], Mapping)]
    if len(wrappers) > 1:
        raise ValueError('Ambiguous checkpoint: provide only one model/ema/state_dict wrapper')
    return (checkpoint[wrappers[0]], wrappers[0]) if wrappers else (checkpoint, 'raw')


def _official_layout():
    # Official layout
    width, patch, depth = 1152, 2, 28
    mappings = {}
    shapes = {}

    def add(source_key, target_key, shape):
        # Pretrained tensor mapping
        mappings[source_key] = target_key
        shapes[source_key] = tuple(shape)

    add('x_embedder.proj.weight', 'patch_embed.weight', (width, 4, patch, patch))
    add('x_embedder.proj.bias', 'patch_embed.bias', (width,))
    for layer, inputs in ((0, 256), (2, width)):
        add(f't_embedder.mlp.{layer}.weight', f'time_mlp.{layer}.weight', (width, inputs))
        add(f't_embedder.mlp.{layer}.bias', f'time_mlp.{layer}.bias', (width,))
    for index in range(depth):
        src, dst = f'blocks.{index}.', f'blocks.{index}.'
        # timm qkv and torch MHA in_proj both concatenate Q,K,V along dim 0.
        add(src + 'attn.qkv.weight', dst + 'attention.in_proj_weight', (3 * width, width))
        add(src + 'attn.qkv.bias', dst + 'attention.in_proj_bias', (3 * width,))
        add(src + 'attn.proj.weight', dst + 'attention.out_proj.weight', (width, width))
        add(src + 'attn.proj.bias', dst + 'attention.out_proj.bias', (width,))
        add(src + 'mlp.fc1.weight', dst + 'mlp.0.weight', (4 * width, width))
        add(src + 'mlp.fc1.bias', dst + 'mlp.0.bias', (4 * width,))
        add(src + 'mlp.fc2.weight', dst + 'mlp.2.weight', (width, 4 * width))
        add(src + 'mlp.fc2.bias', dst + 'mlp.2.bias', (width,))
        add(src + 'adaLN_modulation.1.weight', dst + 'modulation.1.weight', (6 * width, width))
        add(src + 'adaLN_modulation.1.bias', dst + 'modulation.1.bias', (6 * width,))
    add('final_layer.adaLN_modulation.1.weight', 'final_modulation.1.weight', (2 * width, width))
    add('final_layer.adaLN_modulation.1.bias', 'final_modulation.1.bias', (2 * width,))
    shapes.update({
        'final_layer.linear.weight': (patch * patch * 8, width),
        'final_layer.linear.bias': (patch * patch * 8,),
        'y_embedder.embedding_table.weight': (1001, width),
    })
    return mappings, shapes


def _key_map(model=None):
    """Return the official-source to native-target key map for audit tests."""
    return _official_layout()[0]


def load_official_dit(model, path):
    """Validate then transfer official XL/2 tensors; return an audit report.

    All source keys and tensor shapes are checked before model mutation. The
    source may be raw or wrapped once in model/ema/state_dict. Input adapter,
    bridge output head and optional text projection retain constructor values.
    """
    width, patch, depth = 1152, 2, 28
    if (getattr(model, 'hidden_size', None) != width
            or getattr(model, 'num_heads', None) != 16
            or getattr(model, 'mlp_ratio', None) != 4.0
            or getattr(model, 'patch_size', None) != patch
            or len(model.blocks) != depth
            or getattr(model, 'out_channels', None) not in (3, 4)):
        raise ValueError('Official pretrained transfer requires DiT-XL/2: width1152/depth28/heads16/MLP4/patch2/output3-or-4')
    checkpoint = torch.load(str(path), map_location='cpu')
    source, wrapper = _unwrap(checkpoint)
    target = model.state_dict()
    mappings, shapes = _official_layout()
    expected_source = set(shapes) | {'pos_embed'}
    missing, unexpected = expected_source - set(source), set(source) - expected_source
    if missing or unexpected:
        raise ValueError(f'Official DiT keys mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}')
    for key in expected_source:
        tensor = source[key]
        if not torch.is_tensor(tensor) or not tensor.is_floating_point():
            raise ValueError(f'Expected floating pretrained tensor: {key}')
        if key in shapes and tuple(tensor.shape) != shapes[key]:
            raise ValueError(f'Pretrained shape mismatch for {key}: {tuple(tensor.shape)} != {shapes[key]}')
    position = source['pos_embed']
    if position.ndim != 3 or position.shape[0] != 1 or position.shape[2] != width:
        raise ValueError('Pretrained pos_embed must have shape [1, square_token_count, 1152]')
    source_grid = math.isqrt(position.shape[1])
    if source_grid < 1 or source_grid * source_grid != position.shape[1]:
        raise ValueError('Pretrained position token count must be a nonzero square')
    if 'pos_embed' not in target or target['pos_embed'].ndim != 3:
        raise ValueError('Target model lacks a valid position buffer')
    target_grid = model.image_size // patch
    if tuple(target['pos_embed'].shape) != (1, target_grid * target_grid, width):
        raise ValueError('Target position buffer does not match image/patch dimensions')
    if 'condition_offset' not in target or tuple(target['condition_offset'].shape) != (width,):
        raise ValueError('Target model must have a 1152-dimensional condition_offset buffer')

    latent_channels = model.out_channels
    retained = {'input_adapter.weight': (4, 2 * latent_channels, 1, 1), 'input_adapter.bias': (4,),
                'output.weight': (patch * patch * latent_channels, width),
                'output.bias': (patch * patch * latent_channels,)}
    if model.text_projection is not None:
        retained.update({'text_projection.weight': (width, model.context_dim),
                         'text_projection.bias': (width,)})
    if getattr(model, 'spatial_condition_channels', 0):
        retained.update({'spatial_patch_embed.weight': (width, model.spatial_condition_channels, patch, patch),
                         'spatial_patch_embed.bias': (width,)})
    expected_target = set(mappings.values()) | set(retained) | {'pos_embed', 'condition_offset'}
    if set(target) != expected_target:
        raise ValueError('Target model state differs from the supported XL/2 adapter architecture')
    for source_key, target_key in mappings.items():
        if tuple(target[target_key].shape) != shapes[source_key]:
            raise ValueError(f'Target shape mismatch: {target_key}')
    for key, shape in retained.items():
        if tuple(target[key].shape) != shape:
            raise ValueError(f'New adapter/head shape mismatch: {key}')

    # Stage all converted tensors before copying anything into the model.
    if source_grid == target_grid:
        resized_position = position
        position_method = 'exact_copy'
    else:
        spatial = position.float().reshape(1, source_grid, source_grid, width).permute(0, 3, 1, 2)
        resized_position = F.interpolate(spatial, size=(target_grid, target_grid),
                                         mode='bicubic', align_corners=False)
        resized_position = resized_position.permute(0, 2, 3, 1).reshape(1, target_grid * target_grid, width)
        position_method = 'bicubic_align_corners_false'
    staged = dict(target)
    for source_key, target_key in mappings.items():
        staged[target_key] = source[source_key]
    staged['pos_embed'] = resized_position
    staged['condition_offset'] = source['y_embedder.embedding_table.weight'][-1]
    model.load_state_dict(staged, strict=True)
    return {
        'source_path': str(Path(path)), 'wrapper': wrapper, 'architecture': 'DiT-XL/2',
        'source_tensor_count': len(source),
        'exact_loaded_tensor_count': len(mappings),
        'exact_loaded_numel': sum(source[key].numel() for key in mappings),
        'exact_position_tensor_count': int(position_method == 'exact_copy'),
        'exact_position_numel': position.numel() if position_method == 'exact_copy' else 0,
        'latent_channels': latent_channels,
        'latent_size': model.image_size,
        'input_adapter_initialization': getattr(model, 'input_adapter_initialization', 'retained'),
        'spatial_condition_channels': getattr(model, 'spatial_condition_channels', 0),
        'converted': [
            {'source': 'pos_embed', 'target': 'pos_embed', 'method': position_method,
             'source_grid': source_grid, 'target_grid': target_grid},
            {'source': 'y_embedder.embedding_table.weight', 'target': 'condition_offset',
             'method': 'copy_null_class_row', 'row': 1000}],
        'new_parameters': [{'name': key, 'shape': list(target[key].shape), 'numel': target[key].numel()}
                           for key in sorted(retained)],
        'discarded': [
            {'source': 'final_layer.linear.weight', 'reason': 'ImageNet noise/variance head replaced by bridge head'},
            {'source': 'final_layer.linear.bias', 'reason': 'ImageNet noise/variance head replaced by bridge head'},
            {'source': 'y_embedder.embedding_table.weight', 'rows': [0, 999],
             'reason': 'ImageNet class-specific rows unused; null row retained'}],
    }
