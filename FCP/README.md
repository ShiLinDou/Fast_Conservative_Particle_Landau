# FCP

The package. `FullCayley` in [solvers.py](solvers.py) is the entry point, and the other modules are
the pieces of one time step. The Ewald operator has its own folder, see [ewald/](ewald/README.md).

## One step

`FullCayley.step(v, dt, generator=...)` takes the velocities of all $N$ particles and runs four
stages:

1. Build the collision operator at the current state: the drift of every particle, the action
   of the particle covariance on a vector, and its $3\times3$ diagonal blocks.
2. Correct the drift, so that the Cayley map has the right mean displacement.
3. Sample Gaussian noise whose covariance is the particle covariance.
4. Apply the Cayley map, a rotation of all velocities in one plane, which keeps the momentum
   and the kinetic energy exactly.

The scheme is weak first order in the step size.

## Modules

| File | What it does |
|---|---|
| [solvers.py](solvers.py) | `FullCayley`: the settings and `step`, which runs the four stages above |
| [cayley.py](cayley.py) | `drift_lift`, the drift correction of stage 2, and `cayley`, the map of stage 4 |
| [lanczos.py](lanczos.py) | `sample`, the noise of stage 3, with its settings `LANCZOS` and `BUDGET` |
| [ewald/](ewald/README.md) | the Ewald operator of stage 1 for the Coulomb kernel, and the parameter choice |
| [pair.py](pair.py) | the exact pair operator and the Maxwell operator, for reference and testing |
| [noise.py](noise.py) | `standard_normal`, noise that follows one Wiener path across step sizes |
| [diagnostics.py](diagnostics.py) | `check_operator`, the Ewald operator against exact pair sums |

### Solver

`FullCayley(n, device, **options)` holds the settings, and `step(v, dt, generator=...)` returns
the new velocities and an `info` dictionary. With `kernel='coulomb'`, the default, the operator is
the Ewald operator. `kernel='maxwell'` uses Maxwell molecules instead.

### Cayley map

`drift_lift` computes the corrected drift. `cayley` applies the Cayley map: the matrix of the map
has rank two, so it rotates the velocities in one plane and is applied by a $2\times2$ linear
solve.

### Noise sampler

`sample` draws the noise from the action of the covariance and its diagonal blocks, without ever
forming the covariance matrix.

Each particle's $3\times3$ block is divided out first, so the rescaled operator is well
conditioned even when the particles' diffusion spans orders of magnitude, as for a cold core
with a fast tail. The Lanczos rank grows through 8, 12, 16, 24, … and stops when two
consecutive ranks agree on all particles, on the fastest 3 %, and on labelled subsets if
`labels` is given. Typical states stop at rank 16.

The Ewald operator is only approximately positive semidefinite, so negative Ritz values are
dropped. The dropped part must stay within the limits in `BUDGET`, or the step raises. With
`audit=True` the noise is recomputed at much higher ranks and compared.

### Exact pair operator

`PairOperator` is the dense exact operator with exact pair noise, for small clouds. The tests use
it as the reference. `MaxwellMoments` is the exact operator of the Maxwell kernel, used by
`FullCayley(kernel='maxwell')`.

### Coupled noise

`standard_normal(gen, shape, h, base_h=...)` returns the noise `xi` for `step` such that runs with
different step sizes follow one Wiener path, for step-size studies:

```python
v, info = solver.step(v, h, xi=standard_normal(gen, v.shape, h, base_h=finest_h, device=v.device))
```

`device` defaults to the CPU, so pass the state's device when `v` and `gen` are on the GPU.

### Operator check

`check_operator(solver, v)` compares the drift, the diagonal blocks and the covariance action with
exact pair sums on sampled particles: random ones, the fastest ones and the outliers taken off the
mesh. Use it on new initial data and on representative later states.

## Options of `FullCayley`

| Option | Default | Meaning |
|---|---|---|
| `kernel` | `'coulomb'` | `'coulomb'` with the Ewald operator, $N\ge1000$, or `'maxwell'` for testing |
| `eps` | `1e-3` | kernel regularisation |
| `split` | `1.25` | Ewald work split: larger means fewer short pairs and a larger FFT grid |
| `mesh` | `1.6` | mesh refinement at a fixed split |
| `mu_rc` | `3.0` | short-range cutoff, relative to the splitting parameter |
| `order` | `4` | B-spline assignment order: 4, 6, 8, 10 or 12 |
| `aliases` | `1` | alias set of the influence function, 0 for plain deconvolution |
| `truncation` | `'soft'` | long kernel beyond the cloud: smooth taper `'soft'` or sharp cut `'hard'` |
| `box` | `'sigma'` | box ladder from the cloud's rms velocity, or `'fixed'` |
| `sigma` | `None` | rms velocity for `box='sigma'`, e.g. when resuming a run |
| `max_routed` | `32` | number of outliers that may be summed directly |
| `store_u` | `'auto'` | store the pair differences of short pairs when GPU memory allows |
| `block_floor` | `1e-8` | eigenvalue floor of the preconditioner blocks |
| `lanczos`, `budget` | `LANCZOS`, `BUDGET` | overrides of the noise sampler settings |
| `multipliers` | `'closed'` | Fourier multiplier in closed form or by `'quadrature'` |
| `cache_dir` | `None` | cache for the quadrature tables, also set by `FCP_CACHE` |

`split`, `mesh` and `mu_rc` for a target accuracy come from `choose_parameters`, see
[ewald/](ewald/README.md).

`step(v, dt, xi=None, generator=None, labels=None, audit=False)` returns `(v_new, info)`. `info`
contains the Lanczos `rank` and number of `actions`, the positive-part budget, the audit result
when `audit=True`, and the grid: `grid`, `grid_small`, `pairs`, `routed`, `level`, `box`, `sigma`.

To restart a run identically, save with the state the box level `solver.box_level`, the box's
`info['sigma']` and the generator state `gen.get_state()`. On restart, construct the solver with
`sigma=...`, and call `solver.restore_box_level(level)` and `gen.set_state(...)` before the first
step. The same seed gives different noise on different GPU models, so a bitwise replay also needs
the same device.
