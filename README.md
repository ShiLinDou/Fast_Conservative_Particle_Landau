# A Fast Conservative Particle Method for the Free-Space Landau Equation

This repository contains the code of a fast structure-preserving stochastic particle method (FCP) for the spatially homogeneous
Landau equation with the Coulomb kernel, written in PyTorch.

- Every time step is a rank-two Cayley map, so momentum and kinetic energy are conserved to
  roundoff at any step size.
- The collision operator costs $O(N\log N)$ per step: an Ewald splitting into exact short-range
  pairs and a free-space particle–mesh convolution by FFT.
- The correlated noise is sampled by a block-preconditioned Lanczos method, without forming the
  covariance matrix.

It runs on a CPU or a CUDA GPU. A GPU is recommended for $N\gtrsim10^4$.

## Installation

Requires Python ≥ 3.10, NumPy, SciPy and PyTorch.

```bash
pip install .
```

The examples and tests also run from the repository without installing.

## Quick start

```python
import torch
from FCP import FullCayley, check_operator

v = ...                                   # (N, 3) float64 tensor, N >= 1000, e.g. on the GPU
solver = FullCayley(len(v), v.device)     # operator errors about 1e-4 or below
print(check_operator(solver, v))          # compare with exact pair sums on sampled particles
gen = torch.Generator(device=v.device).manual_seed(0)
for _ in range(steps):
    v, info = solver.step(v, 0.01, generator=gen)
```

For another accuracy, choose the Ewald parameters for the cloud:

```python
from FCP import choose_parameters

kw = choose_parameters(len(v), 1e-5, v=v)                  # least work for errors <= 1e-5
solver = FullCayley(len(v), v.device, eps=1e-4, **kw)      # eps <= 1e-4 when tol < 1e-4
```

## Contents

| Folder | Contents |
|---|---|
| [FCP/](FCP/README.md) | the package: `FullCayley` and the pieces of one time step, with its options |
| [FCP/ewald/](FCP/ewald/README.md) | the Ewald operator, and `choose_parameters` for a target accuracy |
| [examples/](examples/README.md) | the first three tests of the paper: anisotropic, product-bimodal and Rosenbluth |
| [tests/](tests/README.md) | checks against dense references |

Each folder has a README with the details.

```bash
python examples/anisotropic.py        # the first test of the paper, N = 64000, on the GPU
```

## Reference

Y. Zhao, S. Dou and H. Lei, *A Fast Conservative Particle Method for the Free-Space Landau Equation*.

## License

MIT, see [LICENSE](LICENSE).
