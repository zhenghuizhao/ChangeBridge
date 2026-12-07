"""Strict model loading and atomic checkpoint IO shared by bridge runners."""
import os
import copy
import json
import math
import random
import tempfile
import warnings
import numpy as np
import torch


def atomic_json(state, path):
    # Atomic json
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix='.checkpoint-index-', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(state, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def validate_best_state(value, global_step, completed_epochs):
    """Validate embedded metadata, never merge in a possibly newer disk index."""
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) - {'top'}:
        raise ValueError('Invalid embedded best-checkpoint metadata')
    result = copy.deepcopy(value)
    for entry in result.values():
        if not isinstance(entry, dict):
            raise ValueError('Best-checkpoint entry must be a mapping')
        loss = entry.get('loss')
        if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
            raise ValueError('Best-checkpoint loss must be finite')
        if (not isinstance(entry.get('global_step'), int) or not 0 <= entry['global_step'] <= global_step
                or not isinstance(entry.get('epoch'), int) or not 1 <= entry['epoch'] <= completed_epochs):
            raise ValueError('Best-checkpoint metadata refers to a future training state')
        if not isinstance(entry.get('run_id'), str) or not entry['run_id']:
            raise ValueError('Best-checkpoint metadata lacks its run identity')
        for key, prefix in (('model_ckpt_name', 'top_model_'), ('optim_sche_ckpt_name', 'top_optim_sche_')):
            name = entry.get(key)
            if (not isinstance(name, str) or not name.startswith(prefix) or not name.endswith('.pth')
                    or '/' in name or '\\' in name):
                raise ValueError('Best-checkpoint metadata contains an invalid artifact name')
    return result

def atomic_save(state, path):
    # Atomic save
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix='.checkpoint-', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def load_weights(net, checkpoint):
    # Load weights
    if not isinstance(checkpoint, dict):
        raise ValueError('Checkpoint must be a mapping')
    state = checkpoint.get('net', checkpoint.get('model', checkpoint))
    if not isinstance(state, dict) or not state:
        raise ValueError('Empty or invalid model state')
    if all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    expected = net.state_dict()
    if set(state) != set(expected):
        raise ValueError('Checkpoint model keys do not match')
    if any(not torch.is_tensor(state[k]) or state[k].shape != v.shape for k,v in expected.items()):
        raise ValueError('Checkpoint tensor shapes/types do not match')
    net.load_state_dict(state, strict=True)

def load_states(objects, states, label):
    # Load states
    if states is None:
        return
    states = [states] if isinstance(states, dict) else states
    if not isinstance(states, (list, tuple)) or len(states) != len(objects or []):
        raise ValueError(label + ' count mismatch')
    if not all(isinstance(s, dict) for s in states):
        raise ValueError(label + ' states must be mappings')
    for obj, state in zip(objects, states):
        obj.load_state_dict(state)

def training_state(runner, stage):
    # Training state
    if stage != 'epoch_end':
        # Mid-epoch data position is not serialized.
        warnings.warn('Emergency checkpoint is weights-only; exact mid-epoch resume is unsupported')
        return {}
    return dict(next_epoch=runner.global_epoch + 1, global_step=runner.global_step,
                optimizer_step=getattr(runner, 'optimizer_step', runner.global_step),
                checkpoint_run_id=getattr(runner, 'checkpoint_run_id', None),
                best_checkpoints=copy.deepcopy(getattr(runner, 'topk_checkpoints', {})),
                optimizer=[o.state_dict() for o in runner.optimizer],
                scheduler=[s.state_dict() for s in (runner.scheduler or [])],
                ema=runner.ema.shadow if runner.use_ema else None,
                python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

def restore_ema_state(runner, shadow):
    """Validate saved EMA before replacing the registered shadow, leaving raw weights intact."""
    if not isinstance(shadow, dict) or set(shadow) != set(runner.ema.shadow):
        raise ValueError('EMA state incompatible')
    for key, value in shadow.items():
        if not torch.is_tensor(value) or value.shape != runner.ema.shadow[key].shape:
            raise ValueError('EMA shape/type mismatch: ' + key)
    runner.ema.shadow = shadow
    runner.ema.reset_device(runner.net)


def restore_training(runner, state):
    # Restore training
    if not state:
        return
    best = validate_best_state(state.get('best_checkpoints'), state['global_step'], state['next_epoch'])
    load_states(runner.optimizer, state['optimizer'], 'optimizer')
    load_states(runner.scheduler, state['scheduler'], 'scheduler')
    runner.global_epoch = state['next_epoch']
    runner.global_step = state['global_step']
    accumulation = getattr(runner.config.training, 'accumulate_grad_batches', 1)
    runner.optimizer_step = int(state.get('optimizer_step', runner.global_step // accumulation))
    runner.topk_checkpoints = best
    if runner.use_ema:
        restore_ema_state(runner, state['ema'])
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] is not None and torch.cuda.is_available():
        if len(state['cuda_rng']) != torch.cuda.device_count():
            raise ValueError('CUDA device count differs from resume checkpoint')
        torch.cuda.set_rng_state_all(state['cuda_rng'])

