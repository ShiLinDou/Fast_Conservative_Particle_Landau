"""Long-range Ewald part: free-space PPPM with B-spline assignment of even order p.

The long kernels, multiplied by a truncation theta(r), are

    D_L(u) = erf(mu r)/r (I - e e^T) + (2 mu/sqrt(pi)) exp(-mu^2 r^2) e e^T,
    A_L(u) = [4 mu exp(-mu^2 r^2)/(sqrt(pi) r) - 2 erf(mu r)/r^2] e,    e = u/r,

with theta = 1 for r <= R0 and 0 for r >= R1. The soft truncation is a smooth Gevrey
taper between R0 and R1. The hard one cuts sharply at R0 = R1 = R.

1. Multiplier. On the big grid of side 6L with P = grid.p nodes per axis the Fourier
   transform is radial, D_hat(k) = f_perp (I - k^k^) + f_para k^k^ and
   A_hat(k) = i a(|k|) k^, and is stored as three tables indexed by the integer |n|^2.
   For a sharp cut at R, with x = kR and g = exp(-k^2/(4 mu^2)), up to O(erfc(mu R)),

       f_perp = 4 pi R^2 j1(x)/x,   f_para = 8 pi (g - j0(x))/k^2 + 2 pi g/mu^2,
       a = 8 pi (g - j0(x))/k.

   The soft truncation takes R = R0 and adds Gauss-Legendre integrals over [R0, R1],
   where erf = 1 and exp = 0. With j_l = j_l(kr),

       f_perp += (4 pi/3) int theta r (2 j0 - j2),   f_para += (8 pi/3) int theta r (j0 + j2),
       a += 8 pi int theta j1.

   multipliers='quadrature' integrates over all of [0, R1] instead.

   Influence function. With the window W(k) = prod_a sinc(k_a h/2)^p and the aliases
   k_m = k + 2 pi m/h, m in A = {-M..M}^3, M = aliases, the multiplier is the
   least-squares influence function

       G_h(k) = sum_{m in A} |W(k_m)|^2 G(k_m) / (sum_{m in A} |W(k_m)|^2)^2,

   which minimises the cell-averaged squared error of the pair response. The tables then
   run up to |n + P m|^2. aliases = 0 is plain deconvolution, G/|W|^2.

2. Discrete kernel. With B-spline weights w_ig the pair response is
   B_ij = sum_{g,g'} w_ig w_jg' G[g - g'], G = h^-3 IFFT(multiplier). Only offsets within
   the particles' stencil span are read, so G is computed on those offsets alone, cropping
   after each 1-D inverse FFT to save memory, and kept on the host.

3. Small grid. G embedded in a periodic cuboid of at least 2 span + 1 nodes per axis gives
   the same B_ij, so every deposit, FFT, multiply, inverse FFT and gather runs on the
   cuboid. The embedded kernel is even for D and odd for A. The discarded parts are
   checked to be roundoff.
"""
import math
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss
from scipy.special import erf

from .params import smooth5

SQRT_PI = math.sqrt(math.pi)
COMPONENTS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))    # symmetric D, then A_x, A_y, A_z
COMPONENT = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (0, 2): 2, (2, 0): 2, (1, 1): 3, (1, 2): 4, (2, 1): 4, (2, 2): 5}
PARITY_TOL = 1e-12
TABLE_VERSION = 1          # bump when quadrature_tables changes, to invalidate cached tables
MULTIPLIERS = ('closed', 'quadrature')
SLAB = 16
ALIASES = 1                # default alias set {-1, 0, 1}^3 of the least-squares influence function


# ------------------------------------------------------------------ radial tables
def _bessel(z):
    """Spherical Bessel j0, j1, j2 with small-argument series."""
    j0, j1, j2 = (np.empty_like(z) for _ in range(3))
    s = np.abs(z) < 1e-5
    zz = z[s]**2
    j0[s] = 1 - zz/6 + zz*zz/120
    j1[s] = z[s] * (1/3 - zz/30 + zz*zz/840)
    j0[~s] = np.sin(z[~s]) / z[~s]
    j1[~s] = np.sin(z[~s]) / z[~s]**2 - np.cos(z[~s]) / z[~s]
    s = np.abs(z) < 1e-4
    zz = z[s]**2
    j2[s] = zz/15 - zz*zz/210 + zz*zz*zz/7560
    zn = z[~s]
    j2[~s] = (3/zn**3 - 1/zn) * np.sin(zn) - 3*np.cos(zn) / zn**2
    return j0, j1, j2


def taper(r, r0, r1):
    """Gevrey cutoff: 1 for r <= r0, 0 for r >= r1, C-infinity in between."""
    t = np.clip((np.asarray(r, dtype=np.float64) - r0) / (r1 - r0), 0.0, 1.0)
    e = lambda s: np.where(s > 0.0, np.exp(-1.0 / np.where(s > 0.0, s, 1.0)), 0.0)
    a, b = e(1.0 - t), e(t)
    return a / (a + b)


def _taper_tail(k, r0, r1, device='cpu'):
    """Contribution of the taper on [R0, R1] to (f_perp, f_para, a, zero) at wave numbers k > 0.

    On [R0, R1] erf(mu r) = 1 and exp(-mu^2 r^2) = 0 to below 1e-17 (mu R0 >= 6 is
    checked by the caller), so D_L = (I - e e^T)/r and A_L = -2 e/r^2 there. With
    2 j0 - j2 = 3 (j0 - j1/x) and j0 + j2 = 3 j1/x (x = k r >= k R0 > 2.8, no series
    needed), the three integrals are Gauss-Legendre sums of sin/cos, done in torch
    on `device` (the GPU makes this a fraction of a second at p ~ 1000).
    """
    kn = np.asarray(k, dtype=np.float64)
    nodes = int(math.ceil(0.6 * float(kn.max()) * (r1 - r0))) + 64     # >= 2 nodes per oscillation, plus margin
    x, w = leggauss(nodes)
    rn = r0 + 0.5*(r1 - r0)*(x + 1.0)
    wn = 0.5*(r1 - r0)*w*taper(rn, r0, r1)
    as_t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)
    k, r, wt = as_t(kn), as_t(rn), as_t(wn)
    out = torch.empty((3, len(kn)), dtype=torch.float64, device=device)
    chunk = max(1, (2**25 if torch.device(device).type == 'cuda' else 2**22) // nodes)
    for s in range(0, len(kn), chunk):
        kc = k[s:s + chunk, None]
        z = kc * r
        sn, cs = torch.sin(z), torch.cos(z)
        j0 = sn / z
        j1 = (sn / z - cs) / z
        out[0, s:s + chunk] = (4*math.pi) * ((j0*r - j1/kc) @ wt)          # (4 pi/3) int theta r (2 j0 - j2)
        out[1, s:s + chunk] = (8*math.pi) * ((j1 / kc) @ wt)               # (8 pi/3) int theta r (j0 + j2)
        out[2, s:s + chunk] = (8*math.pi) * (j1 @ wt)                      # 8 pi int theta j1
    fp, fa, av = out.cpu().numpy()
    return fp, fa, av, (8*math.pi/3) * float((rn*wn).sum())


def _distinct_n2(p):
    """Sorted distinct nonzero nx^2+ny^2+nz^2 over the integer FFT frequencies."""
    n = np.rint(np.fft.fftfreq(p, d=1.0/p)).astype(np.int64)
    sq = np.unique(n**2)
    two = np.unique((sq[:, None] + sq[None, :]).ravel())
    present = np.zeros(3*int(sq.max()) + 1, dtype=bool)
    for s in sq:
        present[two + s] = True
    present[0] = False
    return np.flatnonzero(present)


def _alias_n2(p, aliases):
    """Every |n + p m|^2 > 0 over the FFT frequencies n and |m_a| <= aliases: all integers up to
    3 (p//2 + aliases p)^2 that are sums of three squares (not of the form 4^a (8b + 7))."""
    top = p//2 + aliases*p
    n2 = np.arange(1, 3*top*top + 1, dtype=np.int64)
    odd = n2.copy()
    while True:
        four = odd % 4 == 0
        if not four.any():
            break
        odd[four] //= 4
    return n2[odd % 8 != 7]


def table_n2(p, aliases=0):
    """The integer |n|^2 at which the radial tables are needed."""
    return _distinct_n2(p) if aliases == 0 else _alias_n2(p, aliases)


def quadrature_tables(grid, aliases=0):
    """(f_perp, f_para, a, zero) indexed by |n|^2 by Gauss-Legendre quadrature, with D_hat(0) = zero * I.
    With aliases M > 0 the tables run up to |n + p m|^2 and the node count is scaled by 2M + 1."""
    mu, R, k0 = grid.mu, grid.radius, 2*math.pi / grid.side
    soft = grid.inner < R
    nodes, weights = leggauss(grid.quad*(2*aliases + 1))
    r = 0.5*R*(nodes + 1.0)
    base = 0.5*R*weights * r**2
    if soft:
        base = base * taper(r, grid.inner, R)
    x = mu*r
    al = erf(x) / r
    bl = 2.0*mu*np.exp(-x*x) / SQRT_PI
    ce = 4.0*mu*np.exp(-x*x) / (SQRT_PI*r) - 2.0*erf(x) / r**2
    n2 = table_n2(grid.p, aliases)
    f_perp, f_para, avec = (np.zeros(int(n2.max()) + 1) for _ in range(3))
    chunk = max(1, 4_000_000 // len(r))
    for s in range(0, len(n2), chunk):
        idx = n2[s:s + chunk]
        j0, j1, j2 = _bessel(k0*np.sqrt(idx.astype(np.float64))[:, None] * r[None, :])
        f_perp[idx] = (4*math.pi/3) * ((al*(2*j0 - j2) + bl*(j0 + j2)) * base).sum(1)
        f_para[idx] = (4*math.pi/3) * ((2*al*(j0 + j2) + bl*(j0 - 2*j2)) * base).sum(1)
        avec[idx] = -4*math.pi * (ce*j1*base).sum(1)
    zero = (4*math.pi/3) * ((2*al + bl)*base).sum() if soft else (4*math.pi/3) * R*R * erf(mu*R)
    return f_perp, f_para, avec, float(zero)


def closed_form_tables(grid, device='cpu', aliases=0):
    """(f_perp, f_para, a, zero) indexed by |n|^2, in closed form, with D_hat(0) = zero * I.

    D_L is the Hessian of r erf(mu r) + exp(-mu^2 r^2)/(mu sqrt(pi)), so the radial
    integrals of quadrature_tables can be done exactly. With x = kR and
    g = exp(-k^2/(4 mu^2)), dropping terms of size erfc(mu R):

        f_perp = 4 pi R^2 j1(x)/x,   f_para = 8 pi (g - j0(x))/k^2 + 2 pi g/mu^2,   a = 8 pi (g - j0(x))/k.

    Series are used for x < 0.1, where j1(x)/x and g - j0(x) cancel. For the soft
    truncation these are taken at R = R0 and the taper integrals over [R0, R1] are
    added (_taper_tail). With aliases M > 0 the tables run up to |n + p m|^2.
    """
    mu, R, k0 = grid.mu, grid.inner, 2*math.pi / grid.side
    if mu*R < 6.0:                                   # erfc(mu R) > 2e-17: keep the quadrature
        return quadrature_tables(grid, aliases)
    n2 = table_n2(grid.p, aliases)
    k = k0*np.sqrt(n2.astype(np.float64))
    x = k*R
    q = x*x
    g = np.exp(-k*k / (4*mu*mu))
    small = x < 0.1
    xs = np.where(small, 1.0, x)
    j1_x = np.where(small, 1/3 - q/30 + q*q/840 - q**3/45360 + q**4/3991680,
                    (np.sin(xs) - xs*np.cos(xs)) / xs**3)
    g_j0 = np.where(small, np.expm1(-k*k / (4*mu*mu)) + q/6 - q*q/120 + q**3/5040 - q**4/362880,
                    g - np.sin(xs) / xs)
    f_perp, f_para, avec = (np.zeros(int(n2.max()) + 1) for _ in range(3))
    f_perp[n2] = 4*math.pi*R*R * j1_x
    f_para[n2] = 8*math.pi*g_j0 / (k*k) + 2*math.pi*g / (mu*mu)
    avec[n2] = 8*math.pi*g_j0 / k
    zero = (4*math.pi/3) * R*R * erf(mu*R)
    if grid.radius > R:
        tp, ta, tv, tz = _taper_tail(k, R, grid.radius, device)
        f_perp[n2] += tp
        f_para[n2] += ta
        avec[n2] += tv
        zero += tz
    return f_perp, f_para, avec, float(zero)


def radial_tables(grid, method='closed', device='cpu', aliases=0):
    """The radial tables: 'closed' (closed_form_tables) or 'quadrature' (quadrature_tables)."""
    if method not in MULTIPLIERS:
        raise ValueError(f'multipliers must be one of {MULTIPLIERS}')
    return closed_form_tables(grid, device, aliases) if method == 'closed' else quadrature_tables(grid, aliases)


def cached_radial_tables(grid, cache_dir=None, method='closed', device='cpu', aliases=0):
    """radial_tables with a cache. The quadrature tables are cached as npz (their build is O(p^2 quad)).
    The closed form is fast and is not cached."""
    if method == 'closed':
        return radial_tables(grid, method, device, aliases)
    cache_dir = cache_dir or os.environ.get('FCP_CACHE')
    if not cache_dir:
        return radial_tables(grid, method, aliases=aliases)
    key = hashlib.sha1(repr((TABLE_VERSION, grid.p, grid.side, grid.mu, grid.quad, grid.radius)
                            + ((grid.inner,) if grid.inner < grid.radius else ())
                            + ((('aliases', aliases),) if aliases else ())).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f'radial_{key}.npz'
    if path.exists():
        with np.load(path) as z:
            return z['f_perp'], z['f_para'], z['avec'], float(z['zero'])
    tables = radial_tables(grid, method, aliases=aliases)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.tmp{os.getpid()}.npz')
    np.savez(tmp, f_perp=tables[0], f_para=tables[1], avec=tables[2], zero=tables[3])
    tmp.replace(path)
    return tables


# ------------------------------------------------------------------ B-spline stencil
ORDERS = (4, 6, 8, 10, 12)


def pcs4(points, h, origin):
    """Lattice base index and per-axis cubic B-spline weights (nodes base-1 .. base+2)."""
    t = (points - origin) / h
    base = torch.floor(t).long()
    s = t - base

    def weights(x):
        x2 = x*x
        x3 = x2*x
        return [(1.0 - 3.0*x + 3.0*x2 - x3) / 6.0, (4.0 - 6.0*x2 + 3.0*x3) / 6.0,
                (1.0 + 3.0*x + 3.0*x2 - 3.0*x3) / 6.0, x3 / 6.0]
    return base, [weights(s[:, a]) for a in range(3)]


def bspline(points, h, origin, order=4):
    """Lattice base index and per-axis weights of the cardinal B-spline of even `order` (degree order-1),
    on the nodes base - order/2 + 1 .. base + order/2. Order 4 is pcs4. With u the offset in the cell,
    N^k_j = ((u + k - j) N^(k-1)_(j-1) + (j + 1 - u) N^(k-1)_j)/k, the uniform Cox-de Boor recursion."""
    if order == 4:
        return pcs4(points, h, origin)
    t = (points - origin) / h
    base = torch.floor(t).long()
    s = t - base

    def weights(u):
        b = [torch.ones_like(u)]
        for k in range(1, order):
            b = [((u + k - j)*b[j - 1] if j else 0.0) + ((j + 1 - u)*b[j] if j < k else 0.0) for j in range(k + 1)]
            b = [x / k for x in b]
        return b
    return base, [weights(s[:, a]) for a in range(3)]


class Stencil:
    """The order^3-node B-spline stencil of every particle on a periodic cuboid."""

    def __init__(self, base, w, lo, dims):
        px, py, pz = dims
        p = len(w[0])
        offsets = range(1 - p//2, p//2 + 1)
        idx, wts = [], []
        for a, ox in enumerate(offsets):
            ix = (base[:, 0] + (ox - lo[0])).remainder(px)
            for b, oy in enumerate(offsets):
                iy = (base[:, 1] + (oy - lo[1])).remainder(py)
                for c, oz in enumerate(offsets):
                    iz = (base[:, 2] + (oz - lo[2])).remainder(pz)
                    idx.append((ix*py + iy)*pz + iz)
                    wts.append(w[0][a] * w[1][b] * w[2][c])
        self.idx, self.w, self.nc, self.n = torch.cat(idx), torch.cat(wts), len(idx), len(base)

    def gather(self, field):
        """sum_g w_ig field[g], field flattened to (cells,) or (cells, k)."""
        if field.ndim == 1:
            return (self.w * field[self.idx]).reshape(self.nc, self.n).sum(0)
        return (self.w[:, None] * field[self.idx]).reshape(self.nc, self.n, field.shape[1]).sum(0)


class Multiplier:
    """Cuboid multipliers: md (6, *dims) real for D, ma (3, *dims) = Im for A."""

    def __init__(self, dims, cover, md, ma):
        self.dims, self.cover, self.md, self.ma = tuple(dims), tuple(cover), md, ma
        self.size = dims[0] * dims[1] * dims[2]


# ------------------------------------------------------------------ long-range operator
class LongRange:
    """The long-range PPPM operator of one Ewald grid."""

    def __init__(self, grid, device, cache_dir=None, multipliers='closed', margin=0.05, shrink=1.5,
                 store_factor=1.25, aliases=ALIASES):
        if not isinstance(aliases, int) or aliases < 0:
            raise ValueError('aliases must be an integer >= 0')
        self.grid, self.device, self.dtype = grid, device, torch.float64
        self.p, self.h, self.mu, self.order = grid.p, grid.side / grid.p, grid.mu, grid.order
        self.aliases = aliases
        self.origin = -0.5 * grid.side
        self.scale = grid.p**3 / grid.side**3
        f_perp, f_para, avec, self.zero = cached_radial_tables(grid, cache_dir, multipliers, device, aliases)
        as_t = lambda x: torch.as_tensor(x, device=device, dtype=self.dtype)
        self.f_perp, self.f_para, self.avec = as_t(f_perp), as_t(f_para), as_t(avec)
        self.n = torch.fft.fftfreq(self.p, d=1.0/self.p, device=device, dtype=self.dtype).round().to(torch.int64)
        k = np.fft.fftfreq(self.p, d=self.h) * 2.0*np.pi * self.h / 2.0
        w = np.maximum(np.sinc(k / np.pi)**self.order, 1e-6)            # B-spline window W(k) per axis
        self.w2 = as_t(w * w)
        if aliases:
            # |W(k_m)|^2 per axis for m_a = -M..M (sinc((n + p m)/p)^(2 order)) and their sum d(k)
            n = np.rint(np.fft.fftfreq(self.p, d=1.0/self.p))
            self.wa = as_t(np.stack([np.sinc((n + self.p*m)/self.p)**(2*self.order)
                                     for m in range(-aliases, aliases + 1)]))
            self.wsum = self.wa.sum(0)
        self.eye = torch.eye(3, device=device, dtype=self.dtype)
        self.margin, self.shrink, self.store_factor = margin, shrink, store_factor
        self.store = None          # (H, 9 host tensors): G on offsets |d_a| <= H_a
        self.mult = None
        self._self_kernel = None

    # ---- kernel on the big grid, computed on cropped offsets
    def _component(self, c, nv):
        """Component c of the radial multiplier G(k) at the integer vectors nv = (nx, ny, nz) (broadcast).
        The value at n = 0 is not meaningful (set by the caller)."""
        n2 = nv[0]*nv[0] + nv[1]*nv[1] + nv[2]*nv[2]
        if c < 6:
            i, j = COMPONENTS[c]
            fp = self.f_perp[n2]
            m = (self.f_para[n2] - fp) * (nv[i]*nv[j]) / n2.clamp_min(1)
            if i == j:
                m = m + fp
            return m
        return (1j*self.avec[n2]) * nv[c - 6] / torch.sqrt(n2.clamp_min(1).to(self.dtype))

    def _influence_rows(self, c, s0, e):
        """Rows s0:e (first axis) of multiplier component c: the influence function on the big grid."""
        n, n0 = self.n, self.n[s0:e, None, None]
        if self.aliases == 0:                       # plain deconvolution G/|W|^2
            m = self._component(c, (n0, n[None, :, None], n[None, None, :]))
            m = m / (self.w2[s0:e, None, None] * self.w2[None, :, None] * self.w2[None, None, :])
        else:                                       # least squares over A = {-M..M}^3
            M, p, wa = self.aliases, self.p, self.wa
            m = None
            for a, mx in enumerate(range(-M, M + 1)):
                nx, wx = (n0 + p*mx), wa[a, s0:e, None, None]
                for b, my in enumerate(range(-M, M + 1)):
                    ny, wy = (n + p*my)[None, :, None], wa[b, None, :, None]
                    for d, mz in enumerate(range(-M, M + 1)):
                        nz, wz = (n + p*mz)[None, None, :], wa[d, None, None, :]
                        term = self._component(c, (nx, ny, nz)) * (wx*wy*wz)
                        m = term if m is None else m + term
            den = self.wsum[s0:e, None, None] * self.wsum[None, :, None] * self.wsum[None, None, :]
            m = m / (den*den)
        m = m.to(torch.complex128)
        if s0 == 0:
            m[0, 0, 0] = self.zero if c < 6 and COMPONENTS[c][0] == COMPONENTS[c][1] else 0.0
        return m

    def _build_store(self, H):
        p = self.p
        off = [torch.arange(-H[a], H[a] + 1, device=self.device).remainder(p) for a in range(3)]
        store = []
        for c in range(9):
            t = torch.empty((p, len(off[1]), len(off[2])), device=self.device, dtype=torch.complex128)
            for s0 in range(0, p, SLAB):
                e = min(s0 + SLAB, p)
                m = torch.fft.ifft(self._influence_rows(c, s0, e), dim=2).index_select(2, off[2])
                t[s0:e] = torch.fft.ifft(m, dim=1).index_select(1, off[1])
            g = torch.fft.ifft(t, dim=0).index_select(0, off[0]).real
            store.append((g * self.scale).cpu())
        self.store = (tuple(H), store)
        self._self_kernel = None

    def _build_multiplier(self, want):
        H, store = self.store
        self.mult = None
        dims = [smooth5(2*want[a] + 1) for a in range(3)]
        cover = [min(H[a], (dims[a] - 1) // 2) for a in range(3)]
        index, mask = [], []
        for a in range(3):
            k = torch.arange(dims[a], device=self.device)
            d = torch.where(2*k < dims[a], k, k - dims[a])
            mask.append(d.abs() <= cover[a])
            index.append(d.clamp(-H[a], H[a]) + H[a])
        m3 = (mask[0][:, None, None] & mask[1][None, :, None] & mask[2][None, None, :]).to(self.dtype)
        md = torch.empty((6,) + tuple(dims), device=self.device, dtype=self.dtype)
        ma = torch.empty((3,) + tuple(dims), device=self.device, dtype=self.dtype)
        for c, g in enumerate(store):
            e = g.to(self.device).index_select(0, index[0]).index_select(1, index[1]).index_select(2, index[2])
            f = torch.fft.fftn(e.mul_(m3))
            keep, drop = (f.real, f.imag) if c < 6 else (f.imag, f.real)
            defect = float(drop.abs().max()) / (float(keep.abs().max()) or 1.0)
            if not defect <= PARITY_TOL:
                raise RuntimeError(f'small-grid parity defect {defect:.3e}: the embedded kernel is not even/odd')
            (md[c] if c < 6 else ma[c - 6]).copy_(keep)
        self.mult = Multiplier(dims, cover, md, ma)
        return self.mult

    def multiplier(self, span):
        """A cuboid multiplier whose cover holds the stencil span (cached)."""
        pmax = self.p // 2 - 1
        if any(s > pmax for s in span):
            raise RuntimeError(f'stencil span {span} exceeds the big grid (the free-space check should have failed)')
        want = [min(pmax, max(s + 2, math.ceil(s*(1.0 + self.margin)))) for s in span]
        ideal = math.prod(smooth5(2*w + 1) for w in want)
        m = self.mult
        if m is not None and all(s <= c for s, c in zip(span, m.cover)) and m.size <= self.shrink*ideal:
            return m
        if self.store is None or any(self.store[0][a] < want[a] for a in range(3)):
            self.store = None
            self._build_store([min(pmax, max(w, math.ceil(w*self.store_factor))) for w in want])
        return self._build_multiplier(want)

    def plan(self, points, keep=None):
        """(Stencil, Multiplier) on a cuboid sized by the particles in `keep`."""
        base, w = bspline(points, self.h, self.origin, self.order)
        sel = base if keep is None else base[keep]
        lo = sel.amin(0) - (self.order//2 - 1)
        span = [int(x) for x in (sel.amax(0) + self.order//2 - lo).tolist()]
        mult = self.multiplier(span)
        return Stencil(base, w, [int(x) for x in lo.tolist()], mult.dims), mult

    # ---- the three uses
    def coefficients(self, points, weights):
        """Long-range D_i (without self term) and A_i for every particle given."""
        st, mult = self.plan(points)
        n = len(points)
        mass = torch.zeros(mult.size, device=self.device, dtype=self.dtype)
        mass.index_add_(0, st.idx, weights.repeat(st.nc) * st.w)
        rho = torch.fft.fftn(mass.reshape(mult.dims))
        D = torch.zeros((n, 3, 3), device=self.device, dtype=self.dtype)
        A = torch.zeros((n, 3), device=self.device, dtype=self.dtype)
        for c, (i, j) in enumerate(COMPONENTS):
            D[:, i, j] = D[:, j, i] = st.gather(torch.fft.ifftn(rho * mult.md[c]).real.reshape(-1))
        for i in range(3):     # Re IFFT(i ma rho) = -Im IFFT(ma rho)
            A[:, i] = -st.gather(torch.fft.ifftn(rho * mult.ma[i]).imag.reshape(-1))
        D -= weights[:, None, None] * ((2.0*self.mu/SQRT_PI) * self.eye[None])
        self.last_dims = mult.dims
        return D, A

    def cross(self, plan, weights, x):
        """sum_j w_j D_L(v_i - v_j) x_j over the mesh (self term removed)."""
        st, mult = plan
        grid = torch.zeros((mult.size, 3), device=x.device, dtype=x.dtype)
        grid.index_add_(0, st.idx, (weights[:, None]*x).repeat(st.nc, 1) * st.w[:, None])
        xh = torch.fft.fftn(grid.reshape(mult.dims + (3,)), dim=(0, 1, 2))
        yh = torch.empty_like(xh)
        md = mult.md
        for i in range(3):
            acc = md[COMPONENT[(i, 0)]] * xh[..., 0]
            acc += md[COMPONENT[(i, 1)]] * xh[..., 1]
            acc += md[COMPONENT[(i, 2)]] * xh[..., 2]
            yh[..., i] = acc
        y = st.gather(torch.fft.ifftn(yh, dim=(0, 1, 2)).real.reshape(-1, 3))
        return y - weights[:, None] * (2.0*self.mu/SQRT_PI) * x

    def self_correction(self, points, weights, routed):
        """w_i (U_L(0) - B_ii): the mesh self term of each particle.

        The mesh subtracts the continuum self value 2 mu/sqrt(pi) I, but the
        discrete self response B_ii depends on the particle's position in its
        cell. By separability the (p^3)^2 stencil pairs reduce to the (2p-1)^3
        offsets -(p-1)..p-1. Routed particles have no mesh self term.
        """
        H, store = self.store
        q = self.order
        if self._self_kernel is None:
            sl = tuple(slice(h - q + 1, h + q) for h in H)
            self._self_kernel = torch.stack([g[sl] for g in store[:6]], -1).to(points.device)
        _, w = bspline(points, self.h, self.origin, q)
        auto = []
        for axis in w:
            ws = torch.stack(axis, 1)
            auto.append(torch.stack([(ws[:, max(0, d):min(q, q + d)] * ws[:, max(0, -d):min(q, q - d)]).sum(1)
                                     for d in range(1 - q, q)], 1))
        comp = torch.einsum('ni,nj,nk,ijkc->nc', *auto, self._self_kernel)
        B = torch.empty((len(points), 3, 3), device=points.device, dtype=self.dtype)
        for c, (i, j) in enumerate(COMPONENTS):
            B[:, i, j] = B[:, j, i] = comp[:, c]
        corr = weights[:, None, None] * (2*self.mu/SQRT_PI * self.eye - B)
        corr[routed] = 0
        return corr
