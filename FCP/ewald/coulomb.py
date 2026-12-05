"""Ewald approximation of the regularised Coulomb Landau operator at a frozen state.

With w = 1/N, u_ij = v_i - v_j and U_eps(u) = (|u|^2 I - u u^T)/(|u|^2 + eps^2)^{3/2},

    A_i = -2 w sum_j u_ij/(|u_ij|^2 + eps^2)^{3/2},
    (C x)_i = w sum_j U_eps(u_ij)(x_i - x_j).

C = C_S + C_L: the short pairs of short_range.py plus the mesh of long_range.py.
Particles far from the bulk are routed off the mesh and their long-range pairs are
summed directly, so a few outliers do not enlarge the grid. The diagonal blocks C_ii
include the exact discrete self term of the mesh.
"""
import math

import torch

from .long_range import ALIASES, ORDERS, LongRange
from .params import BOX_MODES, LEVELS, MESH, MU_RC, SPLIT, TRUNCATIONS, admissible_diameter, grid
from .short_range import ShortPairs, long_radial
from .tuning import box_half_width

SQRT_PI = math.sqrt(math.pi)


class EwaldLevel:
    """Ewald operator on one box level (fixed mu, rc, grid)."""

    def __init__(self, n, level, device, *, eps, split, mesh, mu_rc, cache_dir=None, multipliers='closed',
                 truncation='soft', order=4, aliases=ALIASES, box=None):
        self.grid = grid(n, level, split=split, mesh=mesh, mu_rc=mu_rc, truncation=truncation, order=order, box=box)
        self.level, self.eps, self.device = level, eps, device
        self.mu, self.rc = self.grid.mu, self.grid.rc
        self.long = LongRange(self.grid, device, cache_dir, multipliers, aliases=aliases)
        self.eye = torch.eye(3, device=device, dtype=torch.float64)

    def check_free_space(self, bulk):
        """The truncated free-space convolution is exact for the bulk cloud: every pair is
        closer than R0 (untruncated kernel) and the padded convolution does not wrap."""
        g, h = self.grid, self.long.h
        d = float(torch.linalg.vector_norm(bulk.amax(0) - bulk.amin(0)))
        a = 0.5*g.order*h                 # stencil radius
        if g.inner <= d or g.side < d + g.radius + 2.0*a or float(bulk.abs().max()) + a >= 0.5*g.side:
            raise RuntimeError(f'cloud (diameter {d:.3f}) is not admissible on box level {self.level}')

    def long_kernels(self, u):
        """Direct D_L(u), A_L(u), used for pairs touching a routed particle.

        Finite for coincident particles: D_L(0) = (2 mu/sqrt(pi)) I, A_L(0) = 0.
        """
        erf_r, g, exp, r_safe = long_radial(torch.linalg.norm(u, dim=-1), self.mu)
        e = u / r_safe[..., None]
        P = e[..., :, None] * e[..., None, :]
        D = erf_r[..., None, None] * (self.eye.expand_as(P) - P) + (2.0*self.mu/SQRT_PI*exp)[..., None, None] * P
        return D, -g[..., None] * e

    @staticmethod
    def _routed_pairs(points, routed):
        """Bulk indices, and the routed-routed pairs (i1, i2, u) or None."""
        mask = torch.ones(len(points), dtype=torch.bool, device=points.device)
        mask[routed] = False
        bulk = torch.arange(len(points), device=points.device)[mask]
        if len(routed) < 2:
            return bulk, None
        iu = torch.triu_indices(len(routed), len(routed), offset=1, device=points.device)
        po = points[routed]
        return bulk, (routed[iu[0]], routed[iu[1]], (po[:, None] - po[None])[iu[0], iu[1]])

    def routed_coefficients(self, points, w, routed, D, A):
        """Add every long-range pair touching a routed particle, both ways."""
        bulk, pairs = self._routed_pairs(points, routed)
        Dl, Al = self.long_kernels(points[routed][:, None, :] - points[bulk][None, :, :])
        wb, wo = w[bulk], w[routed]
        D[routed] += (Dl * wb[None, :, None, None]).sum(1)
        A[routed] += (Al * wb[None, :, None]).sum(1)
        D.index_add_(0, bulk, (Dl * wo[:, None, None, None]).sum(0))
        A.index_add_(0, bulk, -(Al * wo[:, None, None]).sum(0))
        if pairs is not None:
            i1, i2, u = pairs
            D2, A2 = self.long_kernels(u)
            D.index_add_(0, i1, D2 * w[i2][:, None, None])
            D.index_add_(0, i2, D2 * w[i1][:, None, None])
            A.index_add_(0, i1, A2 * w[i2][:, None])
            A.index_add_(0, i2, -A2 * w[i1][:, None])

    def routed_cross(self, points, w, routed, x, out):
        """Add sum_j w_j D_L(u_ij) x_j for every pair touching a routed particle."""
        bulk, pairs = self._routed_pairs(points, routed)
        Dl, _ = self.long_kernels(points[routed][:, None, :] - points[bulk][None, :, :])
        out[routed] += torch.einsum('obij,obj->oi', Dl * w[bulk][None, :, None, None],
                                    x[bulk].expand(len(routed), -1, -1))
        out.index_add_(0, bulk, torch.einsum('obij,oj->bi', Dl, x[routed] * w[routed][:, None]))
        if pairs is not None:
            i1, i2, u = pairs
            D2, _ = self.long_kernels(u)
            out.index_add_(0, i1, torch.einsum('pij,pj->pi', D2, x[i2] * w[i2][:, None]))
            out.index_add_(0, i2, torch.einsum('pij,pj->pi', D2, x[i1] * w[i1][:, None]))


class EwaldOperator:
    """Frozen operator: drift A, diagonal blocks, and the action x -> C x."""

    def __init__(self, level, points, weights, routed, short, D, A, blocks, meta):
        self.level, self.points, self.weights, self.routed = level, points, weights, routed
        self.short, self.A, self.blocks, self.meta = short, A, blocks, meta
        self.weight = float(weights[0])
        self.D_long = D - short.D          # the short pairs act through their own sum
        keep = None
        if len(routed):
            keep = torch.ones(len(points), dtype=torch.bool, device=points.device)
            keep[routed] = False
        self.plan = level.long.plan(points, keep)

    def apply(self, x_flat):
        x = x_flat.reshape(-1, 3)
        if len(self.routed):
            xr = x.clone()
            xr[self.routed] = 0.0
            cross = self.level.long.cross(self.plan, self.weights, xr)
            cross[self.routed] = 0.0
            self.level.routed_cross(self.points, self.weights, self.routed, x, cross)
        else:
            cross = self.level.long.cross(self.plan, self.weights, x)
        out = torch.einsum('nij,nj->ni', self.D_long, x) - cross
        return (out + self.short.apply(x, self.weight)).reshape(-1)


class EwaldCoulomb:
    """Builds the frozen Ewald operator for a state, choosing the box level and the routed particles.

    box='sigma' (default): the ladder is L_0 * 1.25^k with L_0 = tuning.box_half_width(n, sigma), where sigma
    is the rms velocity per axis of the first state built (or the `sigma` given). It is then fixed, since the
    dynamics conserve it. box='fixed': L_k = 9 * 1.25^k.
    """

    def __init__(self, n, device, *, eps=1e-3, split=SPLIT, mesh=MESH, mu_rc=MU_RC, max_routed=32, cache_dir=None,
                 multipliers='closed', truncation='soft', order=4, aliases=ALIASES, box='sigma', sigma=None):
        if box not in BOX_MODES:
            raise ValueError(f'box must be one of {BOX_MODES}')
        if sigma is not None and not sigma > 0:
            raise ValueError('sigma must be positive')
        if truncation not in TRUNCATIONS:
            raise ValueError(f'truncation must be one of {TRUNCATIONS}')
        if order not in ORDERS:
            raise ValueError(f'order must be one of {ORDERS}')
        if not isinstance(aliases, int) or aliases < 0:
            raise ValueError('aliases must be an integer >= 0')
        self.n, self.device, self.max_routed = n, torch.device(device), max_routed
        self.kw = dict(eps=eps, split=split, mesh=mesh, mu_rc=mu_rc, cache_dir=cache_dir, multipliers=multipliers,
                       truncation=truncation, order=order, aliases=aliases)
        self.box_mode, self.sigma, self.base, self.admissible = box, None, None, None
        if box == 'fixed':
            self.admissible = [admissible_diameter(n, k, split=split, mesh=mesh, truncation=truncation, order=order)
                               for k in range(LEVELS)]
        elif sigma is not None:
            self._set_base(float(sigma))
        self.current = None           # the one resident EwaldLevel
        self._pending = None          # a level restored before the 'sigma' box is known

    def _set_base(self, sigma):
        """Fix the 'sigma' box ladder: L_0 from sigma, and the admissible diameter of each level."""
        kw = self.kw
        self.sigma = sigma
        self.base = box_half_width(self.n, sigma, split=kw['split'], mesh=kw['mesh'], truncation=kw['truncation'],
                                   order=kw['order'])
        self.admissible = [admissible_diameter(self.n, k, split=kw['split'], mesh=kw['mesh'],
                                               truncation=kw['truncation'], order=kw['order'], box=self.base)
                           for k in range(LEVELS)]

    def level(self, k):
        """Make box level k the resident level (built on first use)."""
        if self.admissible is None:               # 'sigma' box not fixed yet: build it with the first state
            self._pending = k
            return None
        if self.current is None or self.current.level != k:
            self.current = None
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            self.current = EwaldLevel(self.n, k, self.device, box=self.base, **self.kw)
        return self.current

    def route(self, points):
        """Return (level, bulk diameter, routed indices). Try the resident level first (a level
        switch rebuilds the mesh kernel), then 0, 1, 2. On each, route the particles with the
        largest |v|, up to max_routed, until the bulk bounding-box diagonal fits the level."""
        order = torch.argsort(torch.linalg.vector_norm(points, dim=1), descending=True)
        resident = [] if self.current is None else [self.current.level]
        for k in resident + [k for k in range(LEVELS) if k not in resident]:
            keep = torch.ones(len(points), dtype=torch.bool, device=points.device)
            for m in range(min(self.max_routed, len(points) - 2) + 1):
                if m:
                    keep[order[m - 1]] = False
                bulk = points[keep]
                d = float(torch.linalg.vector_norm(bulk.amax(0) - bulk.amin(0)))
                if d <= self.admissible[k]:
                    return self.level(k), d, order[:m]
        raise RuntimeError('the cloud does not fit the largest Ewald box, even with routing '
                           f'(box {self.box_mode}, L_0 = {self.base or 9.0:.3g}, sigma = {self.sigma})')

    @torch.no_grad()
    def build(self, v):
        """The frozen EwaldOperator of the state v."""
        if self.admissible is None:               # 'sigma' box: fixed by the first state
            self._set_base(float(((v - v.mean(0))**2).sum(1).mean().sqrt()) / 3**0.5)
            if self._pending is not None:
                self.level(self._pending)
                self._pending = None
        lvl, diameter, routed = self.route(v)
        w = torch.full((len(v),), 1/len(v), device=v.device, dtype=v.dtype)
        keep = torch.ones(len(v), dtype=torch.bool, device=v.device)
        keep[routed] = False
        lvl.check_free_space(v[keep])
        short = ShortPairs(v, w, lvl.rc, lvl.mu, lvl.eps)
        Dl = torch.zeros((len(v), 3, 3), device=v.device, dtype=v.dtype)
        Al = torch.zeros((len(v), 3), device=v.device, dtype=v.dtype)
        if len(routed):
            Dl[keep], Al[keep] = lvl.long.coefficients(v[keep], w[keep])
            lvl.routed_coefficients(v, w, routed, Dl, Al)
        else:
            Dl, Al = lvl.long.coefficients(v, w)
        D, A = short.D + Dl, short.A + Al
        blocks = D + lvl.long.self_correction(v, w, routed)
        meta = dict(level=lvl.level, diameter=diameter, routed=len(routed), pairs=len(short), grid=lvl.grid.p,
                    order=lvl.grid.order, aliases=lvl.long.aliases,
                    grid_small=list(lvl.long.last_dims), mu=lvl.mu, rc=lvl.rc, box=lvl.grid.L, sigma=self.sigma)
        return EwaldOperator(lvl, v, w, routed, short, D, A, blocks, meta)
