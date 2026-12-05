"""The Ewald Coulomb operator: a full step, multiplier tables, truncation, assignment order,
influence function, and the box ladder."""
import itertools
import math

import numpy as np
import torch

from helpers import normal, run_all
from FCP import FullCayley, check_operator
from FCP.ewald.long_range import (COMPONENTS, ORDERS, LongRange, bspline, closed_form_tables, pcs4,
                                  quadrature_tables, taper)
from FCP.ewald.params import (BOX_MARGIN, admissible_diameter, grid, sigma_box_half_width, truncation_radii,
                              unit_diameter)
from FCP.ewald.tuning import TAPER_FRAC, box_half_width, taper_eta

gen = torch.Generator().manual_seed(2026)


def randn(*shape):
    return normal(gen, *shape)


def conserves(out, v):
    return (abs(float(out.square().sum()/v.square().sum() - 1)) < 1e-12
            and float((out.mean(0) - v.mean(0)).abs().max()) < 1e-12)


def test_ewald_coulomb():
    """An N = 1000 step passes check_operator and the audit and conserves. Far outliers are routed."""
    n = 1000
    v = randn(n, 3)*.5
    labels = torch.arange(n) < 10
    v[labels, 0] += 6.
    solver = FullCayley(n, 'cpu')
    check = check_operator(solver, v, labels)
    assert check['passed'], check
    out, info = solver.step(v, .01, generator=gen, labels=labels, audit=True)
    assert info['audit_pass'] and info['rank'] <= 32
    assert conserves(out, v)
    w = v.clone()
    far = 1.2*max(solver.ewald.admissible)                          # beyond every level: they must be routed
    w[:2] = torch.tensor([far, 0., 0.], dtype=torch.float64)        # two coincident routed outliers
    op = solver.build(w)
    assert op.meta['routed'] >= 2
    assert all(bool(torch.isfinite(x).all()) for x in (op.A, op.blocks, op.apply(randn(3*n))))


def test_closed_form_multipliers():
    """Closed-form radial tables equal Gauss-Legendre quadrature (hard truncation)."""
    for n, level, split, mesh in ((1000, 0, 2.0, 1.25), (1000, 2, 1.0, 1.0), (8000, 1, 1.0, 1.25)):
        g = grid(n, level, split=split, mesh=mesh, truncation='hard')
        closed, quad = closed_form_tables(g), quadrature_tables(g)
        assert closed[3] == quad[3]
        for c, q in zip(closed[:3], quad[:3]):
            assert float(abs(c - q).max() / abs(q).max()) < 1e-10


def test_soft_truncation():
    """The taper, the closed form plus taper integrals against quadrature on [0, R1], a larger admissible
    cloud than the hard cut, and soft against hard on an N = 1000 step."""
    r = np.linspace(0., 1., 2001)
    th = taper(r, .25, .75)
    assert th[r <= .25].min() == 1. and th[r >= .75].max() == 0. and float(np.diff(th).max()) <= 1e-15
    for n, level, split, mesh in ((1000, 0, 2.0, 1.25), (1000, 2, 1.0, 1.0), (8000, 1, 1.0, 1.25)):
        g = grid(n, level, split=split, mesh=mesh, truncation='soft')
        assert g.inner < g.radius
        closed, quad = closed_form_tables(g), quadrature_tables(g)
        assert abs(closed[3] - quad[3]) < 1e-10*quad[3]
        for c, q in zip(closed[:3], quad[:3]):
            assert float(abs(c - q).max() / abs(q).max()) < 1e-10
        kw = dict(split=split, mesh=mesh)
        assert admissible_diameter(n, level, truncation='soft', **kw) > admissible_diameter(n, level, truncation='hard', **kw)
    n = 1000                                                             # a cold core with a fast beam
    v = torch.randn((n, 3), generator=torch.Generator().manual_seed(7), dtype=torch.float64)*.5
    v[:10, 0] += 6.
    errors = {}
    for truncation in ('soft', 'hard'):
        solver = FullCayley(n, 'cpu', truncation=truncation)
        errors[truncation] = max(check_operator(solver, v, rows=32)['errors'].values())
        out, _ = solver.step(v, .01, generator=gen)
        assert conserves(out, v)
    assert errors['soft'] <= 1.05*errors['hard'] and errors['soft'] < 2e-4, errors


def test_assignment_order():
    """B-spline weights of every order: partition of unity, nonnegative, PCS4 at order 4. A higher order
    gives a smaller operator error when the mesh dominates."""
    pts = torch.rand((500, 3), generator=gen, dtype=torch.float64)*7 - 3.5
    for p in ORDERS:
        base, w = bspline(pts, .37, -5., p)
        for axis in w:
            ws = torch.stack(axis, 1)
            assert ws.shape[1] == p and float(ws.min()) >= 0 and float((ws.sum(1) - 1).abs().max()) < 1e-13
    b4, w4 = pcs4(pts, .37, -5.)
    t = (pts + 5.)/.37 - b4
    for a in range(3):                      # the recursion reproduces the PCS4 closed form
        x = t[:, a]
        u = [torch.ones_like(x)]
        for k in range(1, 4):
            u = [(((x + k - j)*u[j - 1] if j else 0.) + ((j + 1 - x)*u[j] if j < k else 0.))/k for j in range(k + 1)]
        assert max(float((y - z).abs().max()) for y, z in zip(u, w4[a])) < 1e-14
    n = 1000
    v = randn(n, 3)
    errors = [max(check_operator(FullCayley(n, 'cpu', order=p, mu_rc=4.0), v, rows=16)['errors'].values())
              for p in (4, 8)]                                       # mu_rc 4: the mesh dominates
    assert errors[1] < errors[0]/5, errors


def _direct_pair_response(long, M, vi, vj):
    """The paper's B_ij = Re S^-3 sum_k beta_i conj(beta_j) G_h(k), summed directly over the whole grid, with
    G_h = sum_m |W(k_m)|^2 G(k_m) / (sum_m |W(k_m)|^2)^2 over m in {-M..M}^3. Returns (D_ij, A_ij)."""
    p, S, q = long.p, long.grid.side, long.order
    n = np.rint(np.fft.fftfreq(p, d=1.0/p)).astype(np.int64)
    tab = [t.numpy() for t in (long.f_perp, long.f_para, long.avec)]
    ws = lambda m: np.sinc((n + p*m)/p)**(2*q)

    def G(nx, ny, nz):                       # the 9 components of the radial multiplier at integer vectors
        n2 = nx*nx + ny*ny + nz*nz
        safe, nv = np.maximum(n2, 1), (nx, ny, nz)
        out = [(tab[1][n2] - tab[0][n2])*nv[i]*nv[j]/safe + (tab[0][n2] if i == j else 0) for i, j in COMPONENTS]
        return out + [1j*tab[2][n2]*nv[c]/np.sqrt(safe) for c in range(3)]
    num = [0.]*9
    for mx, my, mz in itertools.product(range(-M, M + 1), repeat=3):
        wt = ws(mx)[:, None, None]*ws(my)[None, :, None]*ws(mz)[None, None, :]
        for c, x in enumerate(G((n + p*mx)[:, None, None], (n + p*my)[None, :, None], (n + p*mz)[None, None, :])):
            num[c] = num[c] + wt*x
    d1 = sum(ws(m) for m in range(-M, M + 1))
    den = (d1[:, None, None]*d1[None, :, None]*d1[None, None, :])**2
    mult = [x/den for x in num]
    for c in range(9):
        mult[c][0, 0, 0] = long.zero if c < 6 and COMPONENTS[c][0] == COMPONENTS[c][1] else 0.

    def beta(v):                             # per axis: sum over the stencil of w_g exp(2 pi i n g / p)
        t = (v - long.origin)/long.h
        out = []
        for a in range(3):
            base = math.floor(t[a])
            nodes = np.arange(base - q//2 + 1, base + q//2 + 1)
            w = [sum((-1)**k*math.comb(q, k)*max(y + q/2 - k, 0.)**(q - 1) for k in range(q + 1))/math.factorial(q - 1)
                 for y in t[a] - nodes]       # centred cardinal B-spline of order q
            out.append((np.array(w)[None, :]*np.exp(2j*np.pi*np.outer(n, nodes)/p)).sum(1))
        return out
    bi, bj = beta(vi), beta(vj)
    f = [bi[a]*np.conj(bj[a]) for a in range(3)]
    prod = f[0][:, None, None]*f[1][None, :, None]*f[2][None, None, :]
    val = [float(np.real((prod*m).sum()))/S**3 for m in mult]
    D = np.zeros((3, 3))
    for c, (i, j) in enumerate(COMPONENTS):
        D[i, j] = D[j, i] = val[c]
    return D, np.array(val[6:])


def test_influence_function():
    """The mesh pair response equals a direct sum of the least-squares influence function (M = aliases,
    M = 0 is plain deconvolution). The radial tables extend to |n + p m|^2. The accuracy is that of M = 0."""
    for order, M, truncation in ((4, 0, 'soft'), (4, 1, 'soft'), (4, 2, 'soft'), (6, 1, 'hard')):
        g = grid(1000, 0, split=0.5, mesh=1.0, order=order, truncation=truncation)      # p = 48
        long = LongRange(g, 'cpu', aliases=M)
        for sep in (0.2, 2.0, 9.0):
            d, vi = randn(3), randn(3)
            pts = torch.stack([vi, vi + d/d.norm()*sep])
            D, A = long.coefficients(pts, torch.tensor([0., 1.], dtype=torch.float64))
            Dd, Ad = _direct_pair_response(long, M, pts[0].numpy(), pts[1].numpy())
            assert float(np.abs(D[0].numpy() - Dd).max()) < 1e-11*np.abs(Dd).max(), (order, M, sep)
            assert float(np.abs(A[0].numpy() - Ad).max()) < 1e-11*np.abs(Ad).max(), (order, M, sep)
    for truncation in ('soft', 'hard'):                                  # tables up to |n + p m|^2
        g = grid(1000, 0, split=0.5, mesh=1.0, truncation=truncation)
        closed, quad = closed_form_tables(g, aliases=1), quadrature_tables(g, aliases=1)
        assert len(closed[0]) - 1 == 3*(g.p//2 + g.p)**2
        for c, q in zip(closed[:3], quad[:3]):
            assert float(abs(c - q).max() / abs(q).max()) < 1e-10
    n, v = 1000, randn(1000, 3)
    errors = [max(check_operator(FullCayley(n, 'cpu', aliases=M, mu_rc=4.0), v, rows=16)['errors'].values())
              for M in (0, 1)]
    assert errors[1] < 1.5*errors[0], errors
    out, info = FullCayley(n, 'cpu').step(v, .01, generator=gen)
    assert info['aliases'] == 1
    assert conserves(out, v)


def test_sigma_box():
    """The 'sigma' box: L_0 follows the rms velocity, is at least h/taper_eta (at most 216 big-grid nodes per
    side) and keeps h on every level. A hot cloud (T = 25) that the fixed ladder cannot hold fits level 0 and
    passes the check. With box='fixed', L_0 = 9. A level restored before the first build waits for sigma."""
    n = 4000
    g0 = torch.Generator().manual_seed(7)
    v = torch.randn(n, 3, generator=g0, dtype=torch.float64)
    v -= v.mean(0)
    assert abs(unit_diameter(64000) - 14.9) < 0.1 and abs(unit_diameter(10**6) - 16.9) < 0.1
    g = grid(n, 0, box=1.0, snap=False)
    r0 = truncation_radii(1.0, 'soft')[0]
    for sig in (1.0, 3.0, 10.0):                    # >= the sigma term, rounded up by at most a 5-smooth gap
        lo = (BOX_MARGIN*sig*unit_diameter(n) + 4*g.h)/r0
        assert lo <= sigma_box_half_width(n, sig) <= 1.12*(lo + g.h), sig
    assert box_half_width(n, 0.01) >= g.h/taper_eta(g.mu*g.h) - 1e-12     # the taper floor
    assert TAPER_FRAC == 0.5 and 6*box_half_width(n, 0.01)/g.h <= 216 + 1e-9
    b3 = sigma_box_half_width(n, 3.0)
    for k in range(3):                                                    # h is the same on every level
        assert abs(grid(n, k, box=b3).h - g.h) < 1e-12
    hot, kw = 5.0*v, dict(split=0.25, mesh=1.6)                           # T = 25: bulk diameter 56 > 35
    fixed = FullCayley(n, 'cpu', box='fixed', **kw)
    try:
        fixed.build(hot)
        raise AssertionError('the fixed ladder should not hold the hot cloud')
    except RuntimeError:
        pass
    s = FullCayley(n, 'cpu', **kw)
    op = s.build(hot)
    assert abs(s.ewald.sigma - 5.0*float(v.pow(2).sum(1).mean().sqrt())/3**0.5) < 1e-9
    assert op.meta['level'] == 0 and abs(op.meta['box'] - box_half_width(n, s.ewald.sigma, **kw)) < 1e-12
    r = check_operator(s, hot)
    assert r['passed'], r['errors']
    op_f = FullCayley(n, 'cpu', box='fixed').build(v)
    assert op_f.meta['box'] == 9.0 and op_f.meta['sigma'] is None
    t = FullCayley(n, 'cpu')
    t.restore_box_level(1)                                                # before the first build: deferred
    op_t = t.build(v)
    assert op_t.meta['level'] == 1 and abs(op_t.meta['box'] - grid(n, 1, box=t.ewald.base).L) < 1e-12


if __name__ == '__main__':
    run_all(globals())
