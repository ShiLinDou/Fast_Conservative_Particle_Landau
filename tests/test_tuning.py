"""Error terms and parameter choice: the bound against sampled mesh responses, choose_parameters by the
estimate and by the bound, and the cloud-aware work model."""
import math

import torch

from helpers import normal, run_all
from FCP import FullCayley, check_operator
from FCP.ewald import EwaldCoulomb, choose_parameters, cloud_model, error_bound
from FCP.ewald.long_range import LongRange
from FCP.ewald.params import grid
from FCP.ewald.short_range import long_radial
from FCP.ewald.tuning import mesh_error

gen = torch.Generator().manual_seed(2026)


def randn(*shape):
    return normal(gen, *shape)


def test_error_bound():
    """Mesh responses of sampled pairs (self pairs included) lie below the bound and within ~7x of it. The
    choices for 1e-3 and 1e-4 pass check_operator, and the bound-based choice meets the bound. The defaults'
    estimate is at most 1e-4 for N = 1e3-1e6."""
    n, mesh, eye = 1000, 1.0, torch.eye(3, dtype=torch.float64)
    for order in (4, 8):
        g = grid(n, 0, mesh=mesh, order=order)
        long = LongRange(g, 'cpu', aliases=0)       # the bound is derived for plain deconvolution
        worst = [0.0, 0.0]
        for _ in range(8):                  # one source (weight 1: its row 0 is the self error), 400 targets
            vj, d = randn(1, 3), randn(400, 3)
            r = torch.exp(torch.empty(400, dtype=torch.float64).uniform_(math.log(1e-3), math.log(6.), generator=gen))/g.mu
            u = d/d.norm(dim=1, keepdim=True)*r[:, None]
            w = torch.zeros(401, dtype=torch.float64)
            w[0] = 1.
            D, A = long.coefficients(torch.cat([vj, vj + u]), w)
            erf_r, gr, ex, rs = long_radial(r, g.mu)
            e = u/rs[:, None]
            P = e[:, :, None]*e[:, None, :]
            DL = erf_r[:, None, None]*(eye - P) + (2*g.mu/math.sqrt(math.pi)*ex)[:, None, None]*P
            worst[0] = max(worst[0], float(torch.linalg.matrix_norm(D[1:] - DL).max()), float(torch.linalg.matrix_norm(D[0])))
            worst[1] = max(worst[1], float((A[1:] + gr[:, None]*e).norm(dim=1).max()), float(A[0].norm()))
        bound = mesh_error(g.mu, g.h, order, g.L)
        for w_, b in zip(worst, bound):
            assert .15*b < w_ <= b, (order, worst, bound)
    v = randn(n, 3)
    for tol in (1e-3, 1e-4):                                            # the estimate: measured errors <= tol
        choice = choose_parameters(n, tol)
        assert error_bound(n, **choice)['estimate']['drift'] <= tol
        check = check_operator(FullCayley(n, 'cpu', **choice), v, tolerance=tol)
        assert check['passed'], (tol, choice, check)
    choice = choose_parameters(n, 1e-4, order=8, bound=True)            # the bound
    b = error_bound(n, **choice)
    assert b['drift'] <= 1e-4 and b['covariance'] <= 1e-4, (choice, b)
    out, _ = FullCayley(n, 'cpu', **choice).step(v, .01, generator=gen)
    assert abs(float(out.square().sum()/v.square().sum() - 1)) < 1e-12
    for m in (1000, 64000, 1024000):                                     # the defaults
        assert max(error_bound(m)['estimate'].values()) <= 1e-4


def test_cloud_parameters():
    """choose_parameters(v=cloud): a Maxwellian keeps about the same split, a (4,4,1) Gaussian gets a smaller one
    with the same s. The estimated pair count and cuboid match the built operator, and the choice meets tol on
    that cloud. A cloud of the wrong size raises."""
    n = 4000
    z = randn(n, 3)
    aniso = z*torch.tensor([2., 2., 1.], dtype=torch.float64)
    base = choose_parameters(n, 1e-4)
    maxw = choose_parameters(n, 1e-4, v=z)
    assert abs(math.log(maxw['split']/base['split'])) < 0.15 and abs(maxw['mu_rc'] - base['mu_rc']) < 0.1, (base, maxw)
    cm = cloud_model(aniso)
    choice = choose_parameters(n, 1e-4, v=cm)
    assert choice['split'] < 0.75*base['split'] and abs(choice['mu_rc'] - base['mu_rc']) < 0.1, (base, choice)
    est = error_bound(n, v=cm, **choice)
    assert max(est['estimate'].values()) <= 1e-4
    op = EwaldCoulomb(n, 'cpu', split=choice['split'], mesh=choice['mesh'], mu_rc=choice['mu_rc']).build(aniso)
    assert abs(est['pairs_per_particle']*n/op.meta['pairs'] - 1) < 0.05, (est['pairs_per_particle']*n, op.meta['pairs'])
    assert abs(est['cuboid']**3/math.prod(op.meta['grid_small']) - 1) < 0.3, (est['cuboid']**3, op.meta['grid_small'])
    check = check_operator(FullCayley(n, 'cpu', **choice), aniso, tolerance=1e-4)
    assert check['passed'], (choice, check)
    try:
        choose_parameters(n + 1, 1e-4, v=cm)
    except ValueError:
        pass
    else:
        raise AssertionError('a cloud of the wrong size must raise')


if __name__ == '__main__':
    run_all(globals())
