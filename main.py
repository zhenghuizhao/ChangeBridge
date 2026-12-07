# -*- coding: utf-8 -*-
"""Train or evaluate ChangeBridge on CPU or GPU."""

import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="TypedStorage is deprecated")

import argparse
import os
import yaml
import copy
import torch
import random
import numpy as np

from utils.config import dict2namespace, get_runner, namespace2dict
import torch.multiprocessing as mp
import torch.distributed as dist


def resolve_runtime_paths(config, args):
    """Resolve only paths used by the selected branch, after CLI overrides."""
    model = config['model']
    dataset = config['data']['dataset_config']
    first_stage = model.get('first_stage_type', 'vqgan').lower()
    first_stage_params = (model['AutoencoderKL']['params'] if first_stage == 'autoencoder_kl'
                          else model['VQGAN']['params'])
    backbone = model['BB']['params']
    if args.data_root is not None:
        dataset['dataset_path'] = args.data_root
    if args.encoder_checkpoint is not None:
        first_stage_params['ckpt_path'] = args.encoder_checkpoint
    if args.dit_checkpoint is not None:
        if backbone.get('denoiser_type', 'unet').lower() != 'dit':
            raise ValueError('--dit-checkpoint requires a DiT configuration')
        backbone['DiTParams']['pretrained_path'] = args.dit_checkpoint
    if args.clip_checkpoint is not None:
        if not model.get('use_text', False):
            raise ValueError('--clip-checkpoint requires a text configuration')
        model['CLIP']['ckpt_path'] = args.clip_checkpoint
    if args.resume_model is not None:
        model['model_load_path'] = args.resume_model
    if args.resume_optim is not None:
        model['optim_sche_load_path'] = args.resume_optim
    if args.resume_training:
        model['resume_training'] = True
    if args.weights_only:
        if args.resume_optim is not None:
            raise ValueError('--weights-only cannot be combined with --resume_optim')
        model['resume_training'] = False
        model.pop('optim_sche_load_path', None)
    if model.get('resume_training', False):
        if not args.train or not model.get('model_load_path'):
            raise ValueError('Full resume requires --train and a model checkpoint')
        if model.get('optim_sche_load_path'):
            raise ValueError('Full resume uses embedded optimizer state; omit --resume_optim')

    paths = [(dataset, 'dataset_path'), (first_stage_params, 'ckpt_path')]
    if backbone.get('denoiser_type', 'unet').lower() == 'dit':
        paths.append((backbone['DiTParams'], 'pretrained_path'))
    if model.get('use_text', False):
        paths.append((model['CLIP'], 'ckpt_path'))
    paths += [(model, 'model_load_path'), (model, 'optim_sche_load_path')]
    for owner, key in paths:
        value = owner.get(key)
        if value is None:
            continue
        expanded = os.path.expanduser(os.path.expandvars(str(value)))
        if '$' in expanded:
            raise ValueError(f'Unresolved environment variable in {key}: {value}; set it or use the CLI override')
        owner[key] = expanded
    return config


def selected_visible_devices(gpu_ids, existing_visibility=None):
    """Interpret CLI GPU indices within the caller's existing visibility mask."""
    tokens = gpu_ids.split(',')
    if not tokens or any(not token.strip().isdigit() for token in tokens):
        raise ValueError('GPU ids must be distinct nonnegative indices, or -1 for CPU')
    indices = [int(token.strip()) for token in tokens]
    if len(set(indices)) != len(indices):
        raise ValueError('Duplicate GPU indices are not allowed')
    if existing_visibility is not None:
        visible = [value.strip() for value in existing_visibility.split(',') if value.strip()]
        if any(index >= len(visible) for index in indices):
            raise ValueError('Requested GPU index is outside CUDA_VISIBLE_DEVICES')
        return ','.join(visible[index] for index in indices)
    return ','.join(map(str, indices))


def parse_args_and_config():
    """Load the YAML configuration and apply command-line overrides."""
    parser = argparse.ArgumentParser(description=globals()['__doc__'])

    parser.add_argument('-c', '--config', type=str, required=True,
                        help='Path to the YAML config file')
    parser.add_argument('-s', '--seed', type=int, default=1234,
                        help='Random seed')
    parser.add_argument('-r', '--result_path', type=str, default='results',
                        help='Directory to save results (if used by runner)')

    parser.add_argument('-t', '--train', action='store_true', default=False,
                        help='Run training; otherwise run testing')
    parser.add_argument('--sample_to_eval', action='store_true', default=False,
                        help='Sample for evaluation (runner-specific feature)')
    parser.add_argument('--sample_at_start', action='store_true', default=False,
                        help='Sample at start (for debugging)')
    parser.add_argument('--save_top', action='store_true', default=False,
                        help='Save checkpoint when top metric improves')

    parser.add_argument('--gpu_ids', type=str, default='0',
                        help='Comma-separated GPU ids like "0,1,2,3"; use "-1" for CPU')
    parser.add_argument('--port', type=str, default='12355',
                        help='DDP master port (single-machine multi-GPU)')

    parser.add_argument('--resume_model', type=str, default=None,
                        help='Path to model checkpoint to resume')
    parser.add_argument('--resume_optim', type=str, default=None,
                        help='Path to optimizer/scheduler checkpoint to resume')
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument('--resume-training', action='store_true',
                              help='Restore the complete epoch-end optimizer, EMA and RNG state')
    resume_group.add_argument('--weights-only', action='store_true',
                              help='Load model weights with a fresh optimizer and step count')
    parser.add_argument('--data-root', help='Override the selected dataset root')
    parser.add_argument('--encoder-checkpoint', help='Override the paired VQ-f4 or KL-f8 checkpoint')
    parser.add_argument('--dit-checkpoint', help='Override the official pretrained DiT checkpoint')
    parser.add_argument('--clip-checkpoint', help='Override the text encoder checkpoint')

    parser.add_argument('--max_epoch', type=int, default=None,
                        help='Override training.n_epochs')
    parser.add_argument('--max_steps', type=int, default=None,
                        help='Override training.n_steps')

    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        dict_config = yaml.load(f, Loader=yaml.FullLoader)
    if not isinstance(dict_config, dict):
        parser.error('Configuration must contain a YAML mapping')
    try:
        dict_config = resolve_runtime_paths(dict_config, args)
    except (KeyError, ValueError) as error:
        parser.error(str(error))

    namespace_config = dict2namespace(dict_config)
    namespace_config.args = args

    # Paths were already overridden and expanded in resolve_runtime_paths.
    # Apply numeric overrides without restoring unexpanded command-line paths.
    if args.max_epoch is not None:
        namespace_config.training.n_epochs = args.max_epoch
    if args.max_steps is not None:
        namespace_config.training.n_steps = args.max_steps

    dict_config = namespace2dict(namespace_config)

    return namespace_config, dict_config


def set_random_seed(SEED: int = 1234) -> None:
    """Set random seeds for reproducibility."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def DDP_run_fn(rank: int, world_size: int, config) -> None:
    """Run one distributed worker."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = config.args.port

    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    try:
        set_random_seed(config.args.seed)

        local_rank = dist.get_rank()
        torch.cuda.set_device(local_rank)

        config.training.device = [torch.device(f"cuda:{local_rank}")]
        config.training.local_rank = local_rank
        print(f'[DDP] rank={rank} using device: {config.training.device}')

        runner = get_runner(config.runner, config)
        if config.args.train:
            runner.train()
        else:
            with torch.no_grad():
                runner.test()

    finally:
        if dist.is_initialized():
            print(f"[DDP] Destroying process group for rank {rank}")
            dist.destroy_process_group()


def CPU_singleGPU_launcher(config) -> None:
    """Run on CPU or one GPU."""
    set_random_seed(config.args.seed)
    runner = get_runner(config.runner, config)
    if config.args.train:
        runner.train()
    else:
        with torch.no_grad():
            runner.test()


def DDP_launcher(world_size: int, run_fn, config) -> None:
    """Start distributed workers."""
    mp.spawn(
        run_fn,
        args=(world_size, copy.deepcopy(config)),
        nprocs=world_size,
        join=True
    )


def main() -> None:
    """Select the training or evaluation device."""
    nconfig, _ = parse_args_and_config()
    args = nconfig.args

    gpu_ids = args.gpu_ids

    if gpu_ids == "-1":
        nconfig.training.use_DDP = False
        nconfig.training.device = [torch.device("cpu")]
        CPU_singleGPU_launcher(nconfig)
    else:
        selected = selected_visible_devices(gpu_ids, os.environ.get('CUDA_VISIBLE_DEVICES'))
        gpu_list = selected.split(',')
        os.environ['CUDA_VISIBLE_DEVICES'] = selected
        if len(gpu_list) > 1:
            nconfig.training.use_DDP = True
            DDP_launcher(world_size=len(gpu_list), run_fn=DDP_run_fn, config=nconfig)
        else:
            nconfig.training.use_DDP = False
            nconfig.training.device = [torch.device('cuda:0')]
            CPU_singleGPU_launcher(nconfig)


if __name__ == "__main__":
    main()
