"""The block-preconditioned Lanczos factor against dense factors."""
import torch

from helpers import dense, normal, rel, run_all
from FCP import FullCayley, MaxwellMoments, PairOperator, cayley, drift_lift
from FCP.lanczos import LANCZOS, block_factors, lanczos_factor, subsets

gen = torch.Generator().manual_seed(2026)


def randn(*shape):
    return normal(gen, *shape)


def test_preconditioned_factor():
    n = 48
    v = randn(n, 3)*.5
    v[:3, 0] += 6.
    op = PairOperator(v[None])
    C = dense(lambda x: op.apply(x.reshape(1, n, 3)).flatten(), 3*n)
    half, inv_half, _ = block_factors(op.diagonal()[0])
    Mh, Mih = torch.block_diag(*half), torch.block_diag(*inv_half)
    H = Mih @ C @ Mih
    lam, U = torch.linalg.eigh(.5*(H + H.T))
    F = Mh @ U @ torch.diag(lam.clamp_min(0).sqrt()) @ U.T
    assert rel(F @ F.T, C) < 1e-12 and float(lam.max()) <= 2 + 1e-10     # C = M^1/2 H M^1/2, 0 <= H <= 2I
    xi = randn(3*n)
    g, d, _, _ = drift_lift(v[None], op.A, op.trace, op.apply)
    eta, info = lanczos_factor(lambda x: C @ x, xi, half, inv_half, v, g[0], d[0], subsets(v), LANCZOS,
                               rank=3*n, negative_limit=1e-4)
    assert rel(eta, F @ xi) < 1e-8                                        # full rank = dense factor
    eta, info = lanczos_factor(lambda x: C @ x, xi, half, inv_half, v, g[0], d[0], subsets(v), LANCZOS,
                               negative_limit=1e-4)
    assert info['rank'] <= 24 and rel(eta, F @ xi) < 1e-4                 # adaptive rank is small


def test_full_maxwell_step_equals_dense():
    n = 30
    v = randn(n, 3)
    xi = randn(n, 3)
    out, info = FullCayley(n, 'cpu', kernel='maxwell').step(v, .01, xi=xi, audit=True)
    op = MaxwellMoments(v)
    C = dense(op.apply, 3*n)
    half, inv_half, _ = block_factors(op.D)
    H = torch.block_diag(*inv_half) @ C @ torch.block_diag(*inv_half)
    lam, U = torch.linalg.eigh(.5*(H + H.T))
    eta = torch.block_diag(*half) @ (U @ (lam.clamp_min(0).sqrt() * (U.T @ xi.flatten())))
    g, d, a, dead = drift_lift(v[None], op.A[None], op.trace[None], lambda x: op.apply(x.flatten()).reshape_as(x))
    ref = cayley(v[None], .1*eta.reshape(1, n, 3) + .01*a, g, d, dead)[0]
    assert rel(out, ref) < 1e-8 and info['audit_pass']


if __name__ == '__main__':
    run_all(globals())
