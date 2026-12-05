"""Time stepper for the particle Landau equation.

FullCayley takes one step of the drift-lifted Cayley map (cayley.py) for all N particles, with
the Ewald operator for Coulomb or the exact O(N) moment operator for Maxwell, and Lanczos
correlated noise. The step conserves momentum and energy to roundoff.
"""
import math

import torch

from .cayley import cayley, drift_lift
from .ewald.long_range import ALIASES
from .ewald.params import MESH, MU_RC, SPLIT
from .lanczos import BUDGET, LANCZOS, check_budget, sample
from .pair import KERNELS, MaxwellMoments


def _check_positive(name, value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')


def _check_state(v, ndim):
    if not isinstance(v, torch.Tensor) or v.ndim != ndim or v.shape[-1] != 3:
        raise ValueError(f'velocities must be a torch tensor with {ndim} dimensions ending in 3')
    if v.dtype != torch.float64 or not bool(torch.isfinite(v).all()):
        raise ValueError('velocities must be finite float64')


class FullCayley:
    """One time step for all N particles, with v of shape (N, 3).

    kernel       'coulomb' (regularised with eps, Ewald operator, needs N >= 1000) or
                 'maxwell' (exact O(N) moment operator, an exact reference case).
    eps          kernel regularisation, default 1e-3. Use eps <= 1e-4 when tol < 1e-4.
    split        Ewald work split: larger means fewer short pairs and a larger FFT grid.
    mesh         FFT grid refinement at a fixed split.
    mu_rc        short-range cutoff s = mu * rc.
                 The defaults (1.25, 1.6, 3.0) are choose_parameters(n, 1e-4): drift and
                 C x errors of about 1e-4 or below. Use choose_parameters(n, tol) for other tol.
    max_routed   number of outliers that may be summed directly instead of growing the box.
    multipliers  long-range Fourier multiplier: 'closed' (closed form, default) or
                 'quadrature' (Gauss-Legendre tables, cached in cache_dir).
    truncation   cutoff of the long kernel beyond the cloud: 'soft' (default, smooth taper
                 from 2.75 L to 3.25 L) or 'hard' (sharp cut at 2 sqrt(3) L).
    order        B-spline assignment order: 4 (PCS4, default), 6, 8, 10 or 12.
    aliases      alias set {-M..M}^3 of the least-squares influence function (default M = 1).
                 M = 0 gives plain deconvolution G/|W|^2.
    box          Ewald box ladder L_0 * 1.25^k, k = 0, 1, 2. 'sigma' (default): L_0 follows the
                 rms velocity per axis of the first state (a conserved quantity). 'fixed': L_0 = 9.
    sigma        rms velocity for box='sigma' instead of the first state's (e.g. on a restart).
    store_u      keep u_ij per short pair (faster action, 24 B/pair): 'auto' when the
                 GPU has room, or True / False.
    block_floor  eigenvalue floor of the preconditioner blocks, relative to the block maximum.
    lanczos      overrides of the stopping settings LANCZOS (lanczos.py).
    budget       overrides of the positive-part limits BUDGET (lanczos.py).
    cache_dir    cache of the quadrature tables, multipliers='quadrature' only. Also set by FCP_CACHE.
    labels       (step) optional boolean mask. The Lanczos rank is then also checked on the
                 labelled and unlabelled particles.
    """

    def __init__(self, n, device='cuda', *, kernel='coulomb', eps=1e-3, split=SPLIT, mesh=MESH, mu_rc=MU_RC,
                 max_routed=32, store_u='auto', block_floor=1e-8, lanczos=None, budget=None, cache_dir=None,
                 multipliers='closed', truncation='soft', order=4, aliases=ALIASES, box='sigma', sigma=None):
        if kernel not in KERNELS:
            raise ValueError(f'kernel must be one of {KERNELS}')
        smallest = 1000 if kernel == 'coulomb' else 2
        if not isinstance(n, int) or n < smallest:
            raise ValueError(f"n must be an integer >= {smallest} for kernel '{kernel}'"
                             + (' (the Ewald parameters are anchored at N = 1000)' if kernel == 'coulomb' else ''))
        for name, value in dict(eps=eps, split=split, mesh=mesh, mu_rc=mu_rc, block_floor=block_floor).items():
            _check_positive(name, value)
        if multipliers not in ('closed', 'quadrature'):
            raise ValueError("multipliers must be 'closed' or 'quadrature'")
        if truncation not in ('soft', 'hard'):
            raise ValueError("truncation must be 'soft' or 'hard'")
        if store_u not in ('auto', True, False):
            raise ValueError("store_u must be 'auto', True or False")
        if not isinstance(aliases, int) or aliases < 0:
            raise ValueError('aliases must be an integer >= 0')
        self.n, self.device, self.kernel = n, torch.device(device), kernel
        self.store_u, self.block_floor = store_u, block_floor
        self.lanczos = {**LANCZOS, **(lanczos or {})}
        self.budget = {**BUDGET, **(budget or {})}
        self.ewald = None
        if kernel == 'coulomb':
            from .ewald import EwaldCoulomb
            self.ewald = EwaldCoulomb(n, self.device, eps=eps, split=split, mesh=mesh, mu_rc=mu_rc,
                                      max_routed=max_routed, cache_dir=cache_dir, multipliers=multipliers,
                                      truncation=truncation, order=order, aliases=aliases, box=box, sigma=sigma)

    def _check(self, v):
        _check_state(v, 2)
        if len(v) != self.n or v.device.type != self.device.type:
            raise ValueError('state does not match the solver N / device')

    def _use_stored_u(self, short):
        if self.store_u != 'auto':
            return self.store_u
        if self.device.type != 'cuda':
            return False
        free, _ = torch.cuda.mem_get_info(self.device)
        reusable = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        return free + reusable > 2*len(short)*3*8 + 2**30      # twice the 24 B/pair, plus 1 GiB headroom

    @torch.no_grad()
    def build(self, v):
        """Frozen operator (A, blocks, apply) and metadata for the state v."""
        self._check(v)
        if self.kernel == 'maxwell':
            op = MaxwellMoments(v)
            op.blocks, op.meta = op.D, dict(kernel='maxwell')
            return op
        op = self.ewald.build(v)
        if self._use_stored_u(op.short):
            op.short.store_u()
        op.meta.update(kernel='coulomb', stored_u=op.short.u is not None)
        return op

    @torch.no_grad()
    def step(self, v, dt, *, xi=None, generator=None, labels=None, audit=False):
        """One step, returns (v+, info). xi: standard normal of shape (N, 3) or (3N,), scaled by
        sqrt(dt) inside. Without xi the noise is drawn from `generator`."""
        self._check(v)
        _check_positive('dt', dt)
        if xi is None:
            xi = torch.randn(v.shape, device=v.device, dtype=v.dtype, generator=generator)
        elif generator is not None:
            raise ValueError('pass either xi or generator, not both')
        if xi.numel() != v.numel() or xi.dtype != v.dtype or xi.device != v.device:
            raise ValueError('xi must be float64 standard normal with N*3 entries on the state device')
        if labels is not None:
            labels = torch.as_tensor(labels, device=v.device)
            if labels.shape != (self.n,) or labels.dtype != torch.bool:
                raise ValueError('labels must be a boolean tensor of shape (N,)')
        op = self.build(v)
        trace = op.blocks.diagonal(dim1=-2, dim2=-1).sum()
        g, d, a, dead = drift_lift(v[None], op.A[None], trace[None], lambda x: op.apply(x.flatten()).reshape_as(x))
        eta, info = sample(op.apply, xi.flatten(), op.blocks, v, g[0], d[0], kernel=self.kernel, labels=labels,
                           settings=self.lanczos, budget=self.budget, block_floor=self.block_floor, audit=audit)
        if self.kernel == 'coulomb':
            check_budget(info, float(trace), op.A, self.budget)
        out = cayley(v[None], math.sqrt(dt)*eta.reshape_as(g) + dt*a, g, d, dead)[0]
        if not bool(torch.isfinite(out).all()):
            raise RuntimeError('the step produced non-finite velocities')
        info.update(op.meta, actions=info['actions'] + 1, trace_C=float(trace),
                    energy_identity_defect=float((v*op.A).sum() + trace/2))
        return out, info

    @property
    def box_level(self):
        """The resident Ewald box level. Save it with the state to restart a run identically."""
        return None if self.ewald is None or self.ewald.current is None else self.ewald.current.level

    def restore_box_level(self, level):
        """Start on box `level` (from box_level), e.g. when resuming a run."""
        if self.ewald is not None and level is not None:
            self.ewald.level(int(level))
