"""Configuration conversion, component construction and lazy runner loading."""
import argparse
import importlib
import omegaconf.dictconfig

from utils.registry import Registers

def dict2namespace(config):
    """Recursively convert mapping values to attribute-access namespaces."""
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict) or isinstance(value, omegaconf.dictconfig.DictConfig):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


def namespace2dict(config):
    """Convert nested namespaces back to the serializable configuration view."""
    conf_dict = {}
    for key, value in vars(config).items():
        if isinstance(value, argparse.Namespace):
            conf_dict[key] = namespace2dict(value)
        else:
            conf_dict[key] = value
    return conf_dict


def get_runner(runner_name, config):
    """Resolve legacy YAML names into the single public runner and bridge mode."""
    if runner_name == 'BBDMRunner_Asy':
        raise ValueError('Legacy BBDMRunner_Asy is not a public entrypoint. '
                         'Use ChangeBridgeRunner with bridge_mode=asy and a layout template.')
    if runner_name in ('ChangeBridgeRunner', 'BBDMRunner_Normal', 'BBDMRunner_Gamma'):
        from models.ChangeBridge import resolve_bridge_mode
        # Validate the requested name and explicit mode before mutating config.
        mode = resolve_bridge_mode(argparse.Namespace(model=config.model, runner=runner_name))
        config.model.bridge_mode = mode
        config.runner = runner_name = 'ChangeBridgeRunner'
        importlib.import_module('runners.bridge_runner')
    import datasets  # Registers the dataset classes when a runner is requested.
    runner = Registers.runners[runner_name](config)
    return runner


