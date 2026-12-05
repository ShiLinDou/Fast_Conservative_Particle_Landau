"""Exact pair operator, pair noise, the Cayley map, Maxwell moments, coupled noise."""
import math

import torch

from helpers import dense, normal, rel, run_all
from FCP import MaxwellMoments, PairOperator, cayley, drift_lift, standard_normal

gen = torch.Generator().manual_seed(2026)


def randn(*shape):
    return normal(gen, *shape)


def test_pair_operator_identities():
    v = randn(1, 8, 3)
    op = PairOperator(v)
    C = dense(lambda x: op.apply(x.reshape_as(v)).flatten(), 24)
    assert float((C - C.T).abs().max()) < 1e-12                        # symmetric
    assert float(torch.linalg.eigvalsh(C).min()) > -1e-12               # PSD
    assert float((C @ v.flatten()).norm()) < 1e-12                       # C V = 0 (energy)
    shift = torch.zeros(8, 3, dtype=torch.float64)
    shift[:, 0] = 1
    assert float((C @ shift.flatten()).norm()) < 1e-12                   # translations (momentum)
    assert abs(float((v*op.A).sum() + op.trace[0]/2)) < 1e-12            # V^T A = -tr C / 2
    g, d, a, dead = drift_lift(v, op.A, op.trace, op.apply)
    assert rel(a, op.apply(op.A)/op.trace[:, None, None]) < 1e-12        # a* = C A / tr C


def test_pair_noise_covariance():
    n, P = 5, 10
    v = randn(1, n, 3)
    op = PairOperator(v.expand(3*P, -1, -1).clone())
    B = op.noise(torch.eye(3*P, dtype=torch.float64).reshape(3*P, P, 3)).reshape(3*P, 3*n).T
    C = dense(lambda x: PairOperator(v).apply(x.reshape_as(v)).flatten(), 3*n)
    assert rel(B @ B.T, C) < 1e-12                                       # E[eta eta^T] = C exactly


def test_cayley_map():
    v = randn(1, 8, 3)
    op = PairOperator(v)
    g, d, a, dead = drift_lift(v, op.A, op.trace, op.apply)
    q = op.noise(randn(1, 28, 3)*math.sqrt(1e-3)) + 1e-3*a
    K = (torch.outer(q.flatten(), g.flatten()) - torch.outer(g.flatten(), q.flatten())) / d[0]
    I = torch.eye(24, dtype=torch.float64)
    ref = torch.linalg.solve(I - K/2, (I + K/2) @ v.flatten()).reshape_as(v)
    out = cayley(v, q, g, d, dead)
    assert rel(out, ref) < 1e-12                                         # Woodbury = dense solve
    assert abs(float(out.square().sum() - v.square().sum())) < 1e-12     # energy
    assert float((out.sum(1) - v.sum(1)).abs().max()) < 1e-12            # momentum


def test_maxwell_moments_equal_pairs():
    v = randn(40, 3) * torch.tensor([1., .3, 2.])
    mom, pair = MaxwellMoments(v), PairOperator(v[None], 'maxwell')
    x = randn(40, 3)
    assert rel(mom.apply(x.flatten()).reshape(40, 3), pair.apply(x[None])[0]) < 1e-12
    assert rel(mom.A, pair.A[0]) < 1e-12 and rel(mom.D, pair.diagonal()[0]) < 1e-12


def test_coupled_noise():
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    fine = sum(torch.randn((4, 3), generator=g2, dtype=torch.float64) for _ in range(4))
    assert rel(standard_normal(g1, (4, 3), .02, base_h=.005), fine/2) < 1e-15
    try:
        standard_normal(g1, (4, 3), .005, base_h=.01)
    except ValueError:
        pass
    else:
        raise AssertionError('a step finer than the stream base must raise')


if __name__ == '__main__':
    run_all(globals())
