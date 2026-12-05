"""Noise that follows one Wiener path across a ladder of step sizes.

A step h on a ladder whose finest step is base_h sums round(h/base_h) of the
finest draws, so coarse and fine runs see the same Brownian path (for weak-error
and step-size studies). h must be a positive integer multiple of base_h.
"""
import math

import torch


def stream_ratio(h, base_h):
    ratio = round(h/base_h)
    if ratio < 1 or abs(ratio*base_h - h) > 1e-12:
        raise ValueError(f'step {h} is not a positive integer multiple of the finest step {base_h}')
    return ratio


def standard_normal(generator, shape, h, *, base_h=None, device=None, dtype=torch.float64):
    """Standard-normal xi for FullCayley.step: the finest draws summed and rescaled."""
    ratio = stream_ratio(h, h if base_h is None else base_h)
    xi = torch.zeros(shape, device=device, dtype=dtype)
    for _ in range(ratio):
        xi.add_(torch.randn(shape, device=device, dtype=dtype, generator=generator))
    return xi / math.sqrt(ratio)

