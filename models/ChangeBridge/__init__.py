"""Lazy construction interfaces for bridge processes and denoising backbones."""

DEFAULT_CONDITION_KEY = 'nocond'


def resolve_bridge_mode(config):
    """Resolve an explicit process mode or a supported historical runner alias.

    The configuration is not mutated. New configurations select ``nonasy`` or
    ``asy`` through ``model.bridge_mode``; an omitted mode defaults to nonasy.
    Historical Normal/Gamma runner names retain their original process choice.
    """
    runner = getattr(config, 'runner', 'ChangeBridgeRunner')
    if runner == 'BBDMRunner_Asy':
        raise ValueError('Legacy BBDMRunner_Asy is not a supported process. '
                         'Use ChangeBridgeRunner with model.bridge_mode=asy.')
    aliases = {'BBDMRunner_Normal': 'nonasy', 'BBDMRunner_Gamma': 'asy'}
    mode = getattr(config.model, 'bridge_mode', aliases.get(runner, 'nonasy'))
    if mode not in ('nonasy', 'asy'):
        raise ValueError('model.bridge_mode must be nonasy or asy')
    if runner in aliases and mode != aliases[runner]:
        raise ValueError(f'model.bridge_mode={mode} conflicts with runner={runner}')
    return mode


def build_denoiser(model_params):
    """Return ``(backbone, backbone_params)`` without adding a module wrapper."""
    kind = getattr(model_params, 'denoiser_type', 'unet').lower()
    if kind == 'unet':
        from models.ChangeBridge.backbones.ChangeBridgeUNet import ChangeBridgeUNet as backbone
        params = model_params.UNetParams
    elif kind == 'dit':
        from models.ChangeBridge.backbones.ChangeBridgeDiT import ChangeBridgeDiT as backbone
        params = model_params.DiTParams
    else:
        raise ValueError(f'Unknown denoiser_type: {kind}')
    return backbone(**vars(params)), params


def build_model(config):
    """Construct an unwrapped model from the complete runtime configuration.

    Device placement and trainable-weight initialization remain the runner's
    responsibility, preserving the original construction and loading order.
    """
    mode = resolve_bridge_mode(config)
    model_config = config.model
    if mode == 'asy':
        if model_config.model_type != 'LBBDM':
            raise ValueError('Asy gamma process requires latent LBBDM')
        if config.data.dataset_type not in ('change_detection_layout', 'change_detection_semantic', 'change_detection_text'):
            raise ValueError('Unsupported asy dataset_type')
        if (getattr(model_config, 'normalize_latent', False)
                or getattr(model_config, 'only_load_latent_mean_std', False)):
            raise ValueError('Asy gamma process requires the paired native latent scale and full model loading')
        from models.ChangeBridge.asymmetric.gamma import GammaBridge
        net = GammaBridge(model_config)
        net.gamma_branch = config.data.dataset_type.removeprefix('change_detection_')
        return net
    if model_config.model_type == 'BBDM':
        from models.ChangeBridge.bridges.BrownianBridgeModel import BrownianBridgeModel
        return BrownianBridgeModel(model_config)
    if model_config.model_type == 'LBBDM':
        from models.ChangeBridge.bridges.LatentBrownianBridgeModel import LatentBrownianBridgeModel
        return LatentBrownianBridgeModel(model_config)
    raise ValueError(f'Unknown model_type: {model_config.model_type}')
