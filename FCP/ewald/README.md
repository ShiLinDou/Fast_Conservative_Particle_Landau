# FCP/ewald

The Ewald operator for the Coulomb kernel. The pair kernel is split into a short part, summed
exactly over close pairs, and a smooth long part, computed on a mesh by FFT. The splitting
parameter grows with $N$, so that the number of short pairs and the number of mesh nodes both grow
like $N$. With the FFTs, an action of the operator costs $O(N\log N)$.

## Files

| File | What it does |
|---|---|
| [params.py](params.py) | the splitting parameter, short-range cutoff and mesh spacing for given `split`, `mesh` and `mu_rc`, the ladder of three box sizes, and the truncation of the long kernel beyond the cloud |
| [short_range.py](short_range.py) | finds the close pairs with a cell list and applies the short kernel |
| [long_range.py](long_range.py) | the long part as a free-space particle–mesh convolution: B-spline assignment of order 4 to 12, the Fourier multiplier of the long kernel in closed form, the least-squares influence function, and FFTs on a small grid fitted to the cloud |
| [coulomb.py](coulomb.py) | combines both parts into the operator of one state, takes far outliers off the mesh and sums their pairs directly, and moves to a larger box when the cloud outgrows the current one |
| [tuning.py](tuning.py) | error estimates and the error bound of the paper, with `choose_parameters`, `error_bound` and `cloud_model` |

## Box and truncation

The mesh covers a box centred at the origin, so keep the mean velocity near zero. By default the
box follows the cloud's rms velocity, which conservation keeps constant, and there are three box
sizes. A cloud that outgrows the largest raises an error. The long kernel ends in a smooth taper beyond the
cloud, which admits larger clouds on a box than a sharp cut. Up to `max_routed` far outliers are
taken off the mesh instead of enlarging the box.

The big grid is built once per box. Every step's FFTs run on a small grid fitted to the cloud, so
the size of the box does not change the time per step.

## Choosing the parameters

The defaults `split=1.25, mesh=1.6, mu_rc=3.0` keep the operator errors at about $10^{-4}$ or
below for clouds of unit scale and $N$ from $10^3$ to $10^6$.

```python
from FCP import FullCayley, choose_parameters, error_bound

kw = choose_parameters(n, 1e-5, v=v)        # estimated errors <= 1e-5, least work for this cloud
solver = FullCayley(n, device, eps=1e-4, **kw)
print(error_bound(n, v=v, **kw))            # estimate, bound, grid sizes, work and memory
```

- With `v=` the work is estimated for that cloud, which can be much faster for clouds far from a
  unit Maxwellian. Choose once from the initial cloud, since conservation keeps its scale.
- `bound=True` uses the paper's guaranteed bound instead of the estimate. The bound is far
  more conservative. `memory=` caps the estimated memory.
- For a tolerance below $10^{-4}$ use `eps` $\le10^{-4}$, and for much colder or hotter states
  check the result with `check_operator`.
