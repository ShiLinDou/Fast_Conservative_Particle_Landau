"""Ewald parameters from an operator tolerance, as selected in the paper.

Error terms. The paper bounds the error of every pair response, for the tensor kernel U and
the drift kernel K, by E_G = E_S + E_F + E_PM + E_Q. With s = mu rc, mesh spacing h and
B-spline order p:

  E_S   the omitted short kernel at rc: mu e_U(s) and mu^2 e_K(s), where
            e_U = [2 (erfc(s)/s)^2 + (4/pi) exp(-2 s^2)]^(1/2),
            e_K = 4 exp(-s^2)/(sqrt(pi) s) + 2 erfc(s)/s^2.
  E_PM  the particle-mesh transfer, (1/S^3) sum_{k in grid} |G^(k)| alpha(k), where
            alpha = prod_a sigma_p(k_a h/2)^2 - 1,   sigma_p(x) = sum_m |x/(x + pi m)|^p.
        It falls like (mu h)^p. It is derived for aliases=0, and the default least-squares
        influence function measures within about 2% of it.
  E_F   the Fourier tail, (1/S^3) sum_{k outside the grid} |G^(k)|, finite only when soft.
  E_Q   roundoff of the closed-form multipliers.
The lattice sums become radial integrals. The mesh terms split into a scale-free Gaussian
part, mu m_U(mu h) and mu^2 m_K(mu h), and a taper part that depends only on h/L.

Estimate and bound.
  estimate   Default. The relative errors of the drift and of C x that check_operator measures,
                 drift ~ 0.19 e_K(s) + 0.017 E_mesh,K/mu^2,   C x ~ 0.09 e_U(s) + 0.011 E_mesh,U/mu.
             CAL holds the largest measured ratios over five test clouds, N = 1000-10^6 for
             the short part and 1000-64000 for the mesh, mu h = 0.25-0.7, p = 4-8. The
             ratios fall as N grows, so the estimate is conservative at large N.
  bound      bound=True. The paper's absolute guarantee: drift error <= E_K and
             ||C~ - C||_2 <= 2 E_U. It is a maximum over pairs, and measured errors are
             10^2-10^4 times smaller.
Beyond rc the unregularised Coulomb kernel is used. It differs from the regularised one by
about eps^2/r^3, at most 6e-6 relative for N <= 10^6 at eps = 1e-3. For tol < 1e-4 use eps <= 1e-4.

Choice. choose_parameters(n, tol) returns split, mesh and mu_rc = s that keep both errors
<= tol at the least work per step, WORK['pair'] P + WORK['grid'] M log2 M + WORK['node'] n p^3,
for P short pairs and an FFT cuboid of M nodes. WORK is in seconds, fitted on an A100.
P and the cuboid are those of a unit-temperature Maxwellian, or of v=cloud if given.

Box. The 'sigma' box keeps L >= h/taper_eta(mu h), so the taper part of the mesh error is
at most TAPER_FRAC of the Gaussian part. This needs at most 216 big-grid nodes per side.
"""
import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erfc, gammainc, polygamma

from .long_range import ORDERS, _taper_tail
from .params import (BOX_MARGIN, BOX_MODES, MESH, MU_RC, REF_BOX, REF_CELLS, REF_MU, REF_N, SPLIT, grid,
                     sigma_box_half_width, truncation_radii, unit_diameter)

WORK = dict(pair=1.20e-8, grid=6.1e-10, node=9e-9)     # seconds per step per pair, per M log2 M, per stencil node
BYTES = dict(pair=160, grid=330)                       # peak bytes per short pair and per cuboid node
CAL = dict(short=(0.09, 0.19), mesh=(0.011, 0.017))   # (C x, drift): largest measured error / term per kernel scale
SPLITS = np.unique(np.round(np.exp(np.linspace(math.log(0.7), math.log(2.5), 65)), 3))
SPLITS_CLOUD = np.unique(np.round(np.exp(np.arange(math.log(0.25), math.log(4.0) + 1e-9, math.log(2.5/0.7)/64)), 3))
MU_RCS = np.arange(1.0, 9.0, 0.01)
TAPER_FRAC = 0.5                                       # 'sigma' box: taper part <= 1/2 of the Gaussian mesh part


# ------------------------------------------------------------------ the error terms
def short_error(mu, s):
    """E_S of U and K at rc = s/mu (s may be an array)."""
    s = np.asarray(s, dtype=float)
    e_u = np.sqrt(2*(erfc(s)/s)**2 + 4/math.pi*np.exp(-2*s*s))
    e_k = 4*np.exp(-s*s)/(math.sqrt(math.pi)*s) + 2*erfc(s)/(s*s)
    return mu*e_u, mu*mu*e_k


def regularisation(rc, eps):
    """|U_eps - U| and |K_eps - K| at rc: the change of the far pairs by the regularisation eps."""
    q = (rc*rc + eps*eps) ** 1.5
    return math.sqrt(2)*abs(1/rc - rc*rc/q), 2*abs(1/(rc*rc) - rc/q)


def _sigma(x, p):
    """sum_m (x/(x + pi m))^p for even p and |x| < pi: (x/pi)^p [psi^(p-1)(y) + psi^(p-1)(1-y)]/(p-1)!, y = |x|/pi."""
    y = np.maximum(np.abs(x)/math.pi, 1e-8)
    return y**p * (polygamma(p - 1, y) + polygamma(p - 1, 1 - y)) / math.factorial(p - 1)


@lru_cache(maxsize=None)
def _angular(p):
    """z = |k| h/2 and the totals over directions of alpha and of the in-grid indicator."""
    nd = 48
    c, wc = leggauss(nd)
    f, wf = leggauss(nd)
    c, wc = 0.5*(c + 1), 0.5*wc                    # cos(theta) on one octant
    f, wf = 0.25*math.pi*(f + 1), 0.25*math.pi*wf
    st = np.sqrt(1 - c*c)[:, None]
    d = np.stack([np.broadcast_to(st*np.cos(f), (nd, nd)), np.broadcast_to(st*np.sin(f), (nd, nd)),
                  np.broadcast_to(c[:, None], (nd, nd))], -1).reshape(-1, 3)
    w = 8*(wc[:, None]*wf[None, :]).reshape(-1)
    z = np.linspace(0.0, math.sqrt(3)*math.pi/2, 241)
    x = z[:, None, None]*d[None]
    inside = (x.max(-1) <= math.pi/2).astype(float)
    return z, (inside*(np.prod(_sigma(x, p), -1)**2 - 1)) @ w, inside @ w


def _radial(q, F, h, p):
    """E_PM + E_F for a radial multiplier norm F(q) on the uniform grid q, at spacing h."""
    z, mean_alpha, mean_in = _angular(p)
    zq = np.minimum(q*h/2, z[-1])
    w = np.interp(zq, z, mean_alpha) + 4*math.pi - np.interp(zq, z, mean_in)
    return (F*q*q*w).sum()*(q[1] - q[0]) / (2*math.pi)**3


@lru_cache(maxsize=None)
def _gauss_table(p):
    """m_U, m_K: E_F + E_PM of the untruncated multiplier at mu = 1, on a log grid of mu h."""
    q = np.arange(0.0025, 40.0, 0.0025)
    g = np.exp(-q*q/4)
    FU, FK = 8*math.pi/(q*q)*(1 + q*q/4)*g, 8*math.pi*g/q
    mh = np.exp(np.linspace(math.log(0.005), math.log(1.5), 120))
    return mh, np.array([[_radial(q, F, x, p) for x in mh] for F in (FU, FK)])


@lru_cache(maxsize=None)
def _taper_table(p):
    """tau_U, tau_K: E_F + E_PM of G^ - G^ untruncated on the box L = 1, on a log grid of h/L."""
    r0, r1 = truncation_radii(1.0, 'soft')
    q = np.arange(0.05, 2000.0, 0.05)
    x = q*r0
    j0, j1_x = np.sin(x)/x, (np.sin(x) - x*np.cos(x))/x**3
    tp, ta, tv, _ = _taper_tail(q, r0, r1)
    FU = np.sqrt(2*(4*math.pi*r0*r0*j1_x + tp)**2 + (-8*math.pi*j0/(q*q) + ta)**2)
    FK = np.abs(-8*math.pi*j0/q + tv)
    eta = np.exp(np.linspace(math.log(2e-4), math.log(0.2), 90))
    return eta, np.array([[_radial(q, F, x, p) for x in eta] for F in (FU, FK)])


def _interp(x, grid_x, table):
    return np.exp(np.interp(np.log(x), np.log(grid_x), np.log(np.maximum(table, 1e-300))))


def mesh_error(mu, h, order, L=REF_BOX):
    """E_F + E_PM of U and K (h and L may be arrays). Below the tables their end value is used (conservative)."""
    mh, m = _gauss_table(order)
    eta, tau = _taper_table(order)
    if np.max(mu*h) > mh[-1]*(1 + 1e-12) or np.max(np.asarray(h)/np.asarray(L)) > eta[-1]*(1 + 1e-12):
        raise ValueError(f'mesh too coarse for the error tables (mu h <= {mh[-1]}, h/L <= {eta[-1]})')
    return (mu*_interp(mu*h, mh, m[0]) + _interp(h/L, eta, tau[0])/L,
            mu*mu*_interp(mu*h, mh, m[1]) + _interp(h/L, eta, tau[1])/(L*L))


def taper_eta(mu_h, order=4, frac=TAPER_FRAC):
    """Largest h/L at which the taper part of the mesh error is at most frac times the Gaussian part, for U and K.
    By scale invariance the ratios depend on eta = h/L and x = mu h only:
        U: eta tau_U(eta) / (x m_U(x)),     K: eta^2 tau_K(eta) / (x^2 m_K(x)).
    The 'sigma' box keeps L >= h/taper_eta(mu h). mu_h may be an array."""
    mh, m = _gauss_table(order)
    eta, tau = _taper_table(order)
    x = np.clip(np.atleast_1d(np.asarray(mu_h, dtype=float)), mh[0], mh[-1])
    gU, gK = x*_interp(x, mh, m[0]), x*x*_interp(x, mh, m[1])
    bad = ((eta*tau[0])[None, :] > frac*gU[:, None]) | ((eta*eta*tau[1])[None, :] > frac*gK[:, None])
    first = np.where(bad.any(1), bad.argmax(1), len(eta))       # the first eta that violates
    out = eta[np.maximum(first - 1, 0)]
    return out if np.ndim(mu_h) else float(out[0])


def box_half_width(n, sigma, *, split=SPLIT, mesh=MESH, truncation='soft', order=4, box='sigma'):
    """L_0 of box level 0: the 'sigma' box with the taper floor, or 9 for box='fixed'."""
    if box not in BOX_MODES:
        raise ValueError(f'box must be one of {BOX_MODES}')
    if box == 'fixed':
        return REF_BOX
    g = grid(n, 0, split=split, mesh=mesh, truncation=truncation, order=order, snap=False, box=1.0)
    return sigma_box_half_width(n, sigma, split=split, mesh=mesh, truncation=truncation, order=order,
                                eta=taper_eta(g.mu*g.h, order))


def cloud_model(v, *, pairs=2_000_000, sub=20_000, switch=1e-3, seed=0):
    """What the work estimate needs from a cloud v (n x 3): the fraction P(r) of pairs closer than r on a log grid
    of r covering every rc = s/mu that choose_parameters tries, and the per-axis extent. P comes from `pairs`
    random pairs, and where it is below `switch` from a k-d tree count of `sub` particles against all (about 1%
    from the exact count at n = 64000 and 10^6, in a few seconds at 10^6)."""
    from scipy.spatial import cKDTree
    if hasattr(v, 'detach'):
        v = v.detach().cpu().numpy()
    v = np.asarray(v, dtype=float)
    n = len(v)
    rng = np.random.default_rng(seed)
    scale = REF_MU * (n / REF_N) ** (1/3)
    r = np.exp(np.linspace(math.log(0.9*MU_RCS[0]/(scale*SPLITS_CLOUD[-1])),
                           math.log(1.1*MU_RCS[-1]/(scale*SPLITS_CLOUD[0])), 96))
    i = rng.integers(0, n, pairs)
    j = rng.integers(0, n - 1, pairs)
    j += j >= i
    d = np.sort(np.linalg.norm(v[i] - v[j], axis=1))
    P = np.searchsorted(d, r, side='right') / pairs
    small = P < switch
    if small.any():
        m = min(n, sub)
        idx = rng.choice(n, m, replace=False)
        c = cKDTree(v[idx]).count_neighbors(cKDTree(v), r[small])
        P[small] = (c - m) / (m * (n - 1))
    sigma = float(np.sqrt(((v - v.mean(0))**2).sum(1).mean()/3))
    return dict(n=n, r=r, P=P, extent=v.max(0) - v.min(0), sigma=sigma)


def work(n, mu, s, h, order, weights=None, cloud=None):
    """Estimated seconds per step of the short range and of the long range, and (pairs, cuboid side), for a
    unit-temperature Maxwellian of n particles (the cloud spans about 2 sqrt(2 ln n) per axis), or for the
    cloud of cloud_model (pairs from its P(rc), cuboid from its extent, side = cuboid nodes^(1/3))."""
    w = WORK if weights is None else weights
    if cloud is None:
        pairs = 0.5*n*n * gammainc(1.5, (s/mu)**2/4)
        side = 2*1.05*(2*math.sqrt(2*math.log(n))/h + 3 + order) + 1
        m = side**3
    else:
        pairs = 0.5*n*(n - 1) * np.interp(np.log(s/mu), np.log(cloud['r']), cloud['P'])
        m = 1.0
        for e in cloud['extent']:
            m = m * (2*1.05*(e/h + 3 + order) + 1)
        side = m ** (1/3)
    return w['pair']*pairs, w['grid']*m*np.log2(m) + w['node']*n*order**3, pairs, side


def _scaled(u, k, mu, part, bound):
    """(C x, drift) terms of one part, 'short' or 'mesh': the bound (2 E_U, E_K) or the estimate (CAL times
    E_U/mu, E_K/mu^2)."""
    if bound:
        return 2*u, k
    cu, ck = CAL[part]
    return cu*u/mu, ck*k/(mu*mu)


def error_bound(n, *, split=SPLIT, mesh=MESH, mu_rc=MU_RC, order=4, eps=1e-3, weights=None, v=None, box='sigma'):
    """The errors of FullCayley(n, split=..., mesh=..., mu_rc=..., order=..., box=...) with the soft truncation: the
    paper's bound (drift = E_K, covariance = 2 E_U, absolute, short and mesh parts), the estimate (relative,
    as check_operator measures), the regularisation of the far pairs, and the derived parameters and estimated work
    (for a unit-temperature Maxwellian, or for the cloud v: an n x 3 array or a cloud_model), on box level 0."""
    cloud = _cloud(v, n)
    sigma = 1.0 if cloud is None else cloud.get('sigma', 1.0)
    L0 = box_half_width(n, sigma, split=split, mesh=mesh, order=order, box=box)
    g = grid(n, 0, split=split, mesh=mesh, mu_rc=mu_rc, truncation='soft', order=order,
             box=None if box == 'fixed' else L0)
    sU, sK = (float(x) for x in short_error(g.mu, mu_rc))
    mU, mK = (float(x) for x in mesh_error(g.mu, g.h, order, g.L))
    eU, eK = (a + b for a, b in zip(_scaled(sU, sK, g.mu, 'short', False), _scaled(mU, mK, g.mu, 'mesh', False)))
    t_short, t_long, pairs, side = work(n, g.mu, mu_rc, g.h, order, weights, cloud)
    return dict(drift=sK + mK, covariance=2*(sU + mU), short=dict(U=sU, K=sK), mesh=dict(U=mU, K=mK),
                estimate=dict(drift=eK, covariance=eU), regularisation=dict(zip('UK', regularisation(g.rc, eps))),
                mu=g.mu, rc=g.rc, s=mu_rc, h=g.h, mu_h=g.mu*g.h, k_c=math.pi/g.h, order=order, grid=g.p,
                box=g.L, sigma=sigma,
                pairs_per_particle=float(pairs/n), cuboid=float(side), seconds_short=float(t_short),
                seconds_long=float(t_long), memory_gb=float((BYTES['pair']*pairs + BYTES['grid']*side**3)/1e9))


# ------------------------------------------------------------------ the choice
def _cloud(v, n):
    if v is None:
        return None
    cloud = v if isinstance(v, dict) else cloud_model(v)
    if cloud['n'] != n:
        raise ValueError(f"the cloud has {cloud['n']} particles, not n = {n}")
    return cloud


def choose_parameters(n, tol=1e-4, *, order=4, bound=False, memory=None, weights=None, v=None, box='sigma'):
    """dict(split, mesh, mu_rc, order) for FullCayley(n, **choose_parameters(n, tol)), of least estimated work
    per step, with drift and C x errors <= tol: relative errors as check_operator measures them, by the estimate
    (default), or absolute errors by the paper's bound (bound=True). memory (bytes, optional) caps the
    estimated peak GPU memory. ValueError if nothing meets tol (a higher order helps for small tol).
    v (optional, the initial cloud: n x 3 array or tensor, or a cloud_model) replaces the unit-temperature
    Maxwellian of the work estimate by that cloud (its pair count and cuboid), and lets split range over 0.25-4.
    The accuracy part is the same. The mesh error is evaluated on the box of FullCayley(..., box=box): for 'sigma'
    at L >= max(the cloud's sigma box, h/taper_eta(mu h)) (sigma of v, else 1)."""
    cloud = _cloud(v, n)
    if box not in BOX_MODES:
        raise ValueError(f'box must be one of {BOX_MODES}')
    if not tol > 0:
        raise ValueError('tol must be positive')
    if order not in ORDERS:
        raise ValueError(f'order must be one of {ORDERS}')
    best = None
    mh, eta = _gauss_table(order)[0], _taper_table(order)[0]
    sigma = 1.0 if cloud is None else cloud.get('sigma', 1.0)
    L_sigma = BOX_MARGIN * sigma * unit_diameter(n) / truncation_radii(1.0, 'soft')[0]      # lower bound of L_0
    for split in (SPLITS if cloud is None else SPLITS_CLOUD):
        mu = REF_MU * split * (n / REF_N) ** (1/3)
        sU, sK = _scaled(*short_error(mu, MU_RCS), mu, 'short', bound)
        ok = (sU < tol) & (sK < tol)
        hs = mh / mu
        L = np.full_like(hs, REF_BOX) if box == 'fixed' else np.maximum(L_sigma, hs/taper_eta(mh, order))
        keep = hs/L <= eta[-1]
        hs, L = hs[keep], L[keep]
        if not ok.any() or not len(hs):
            continue
        mU, mK = _scaled(*mesh_error(mu, hs, order, L), mu, 'mesh', bound)      # increasing in h
        mU, mK = np.maximum.accumulate(mU), np.maximum.accumulate(mK)
        s = MU_RCS[ok]
        i = np.minimum(np.searchsorted(mU, tol - sU[ok], side='right'),
                       np.searchsorted(mK, tol - sK[ok], side='right')) - 1
        s, i = s[i >= 0], i[i >= 0]                                     # the coarsest mesh that fits each s
        if not len(s):
            continue
        m_ref = np.ceil(REF_MU*split*2*REF_BOX / (mu*hs[i]))           # grid(): h = 19.8 split/(m_ref mu)
        h = REF_MU*split*2*REF_BOX / (m_ref*mu)
        t_short, t_long, pairs, side = work(n, mu, s, h, order, weights, cloud)
        t = t_short + t_long
        if memory is not None:
            t = np.where(BYTES['pair']*pairs + BYTES['grid']*side**3 <= memory, t, np.inf)
        k = int(np.argmin(t))
        if np.isfinite(t[k]) and (best is None or t[k] < best[0]):
            best = (t[k], dict(split=float(split), mesh=float(m_ref[k]/(REF_CELLS*split)), mu_rc=float(s[k]), order=order))
    if best is None:
        raise ValueError(f'no setting meets tol = {tol:g} at N = {n} with order {order}' +
                         ('' if memory is None else f' within {memory:.3g} bytes'))
    return best[1]
