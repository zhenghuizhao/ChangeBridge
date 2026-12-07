"""EMA tracking and exception-safe evaluation weight switching."""
from contextlib import contextmanager
from functools import wraps

import torch.nn as nn


class EMA:
    # Exponential moving average of model weights
    def __init__(self, ema_decay):
        # EMA initialization
        super().__init__()
        self.ema_decay = ema_decay
        self.backup = {}
        self.shadow = {}

    def register(self, current_model: nn.Module):
        # Register
        for name, param in current_model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def reset_device(self, current_model: nn.Module):
        # Reset device
        for name, param in current_model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.shadow[name].to(param.data.device)

    def update(self, current_model: nn.Module, with_decay=True):
        # Update
        for name, param in current_model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                if with_decay:
                    new_average = (1.0 - self.ema_decay) * param.data + self.ema_decay * self.shadow[name]
                else:
                    new_average = param.data
                self.shadow[name] = new_average.clone()

    def apply_shadow(self, current_model: nn.Module):
        # Apply shadow
        for name, param in current_model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data
                param.data = self.shadow[name]

    def restore(self, current_model: nn.Module):
        # Restore
        for name, param in current_model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


@contextmanager
def evaluation_weights(runner):
    """Temporarily select EMA weights while preserving the caller's model mode."""
    was_training = runner.net.training
    applied = False
    try:
        runner.apply_ema()
        applied = True
        runner.net.eval()
        yield
    finally:
        try:
            if applied:
                runner.restore_ema()
        finally:
            runner.net.train(was_training)


def with_evaluation_weights(fn):
    # With evaluation weights
    @wraps(fn)
    def wrapped(self, *args, **kwargs):
        # Evaluation with selected weights
        with evaluation_weights(self):
            return fn(self, *args, **kwargs)
    return wrapped
