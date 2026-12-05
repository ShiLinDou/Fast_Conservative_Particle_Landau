"""Shared helpers for the tests: import path, small dense references."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # run without installing the package
torch.set_num_threads(4)


def rel(a, b):
    """Relative difference |a - b| / |b|."""
    return float((a - b).norm() / b.norm())


def dense(apply, dim):
    """Dense matrix of the linear map `apply` on R^dim."""
    return torch.stack([apply(x) for x in torch.eye(dim, dtype=torch.float64)], 1)


def normal(gen, *shape):
    """Standard-normal float64 tensor drawn from `gen`."""
    return torch.randn(shape, generator=gen, dtype=torch.float64)


def run_all(namespace):
    """Run every test_* function of a module (for `python tests/<file>.py` without pytest)."""
    for name, fn in list(namespace.items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
