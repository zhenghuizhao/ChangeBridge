"""Drift at every interior time, with an explicit terminal boundary fix."""
import math
import torch


def literal_coefficient(time, gamma):
    # Literal coefficient
    if not torch.isfinite(time).all() or (time < 0).any() or (time > 1).any():
        raise ValueError('Time must be finite in [0,1]')
    if not torch.isfinite(gamma).all() or (gamma <= 0).any() or (gamma > 1).any():
        raise ValueError('Gamma must be finite in (0,1]')
    return time * gamma


def boundary_coefficient(time, gamma):
    # Boundary coefficient
    literal = literal_coefficient(time, gamma)
    return torch.where(time == 1, torch.ones_like(literal), literal)


def forward_bridge(target, source, time, gamma, noise, max_var=1.):
    # Forward bridge
    if not math.isfinite(max_var) or max_var <= 0:
        raise ValueError('Variance scale must be finite and positive')
    a = boundary_coefficient(time, gamma)
    variance = 2 * max_var * time * (1 - time)
    objective = a * (source - target) + variance.sqrt() * noise
    state = torch.where(time == 1, source, target + objective)
    return state, objective


def reverse_posterior(state, target_estimate, source, time, next_time, gamma, max_var=1.):
    # Reverse posterior
    literal_coefficient(time, gamma)
    next_a = literal_coefficient(next_time, gamma)
    if not math.isfinite(max_var) or max_var <= 0 or (next_time >= time).any():
        raise ValueError('Require positive variance and 0 <= next_time < time <= 1')
    terminal = time == 1
    if ((state != source) & terminal).any():
        raise ValueError('The terminal state must equal composed source exactly')
    ratio = next_time / time
    interior_mean = (1 - ratio) * target_estimate + ratio * state
    # At T the source is deterministic and conveys no residual-noise observation.
    initial_mean = (1 - next_a) * target_estimate + next_a * source
    mean = torch.where(terminal, initial_mean, interior_mean)
    variance = 2 * max_var * next_time * (1 - ratio)
    return mean, variance
