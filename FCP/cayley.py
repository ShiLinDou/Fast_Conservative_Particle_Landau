"""Drift lift and the rank-two Cayley map.

With all velocities flattened into V (length 3n), one step is

    g = -A,   d = V^T g,   a* = A - (C g - tr(C) g) / (2 d),
    q = sqrt(h) eta + h a*,   K = (q g^T - g q^T) / d,
    V+ = (I - K/2)^{-1} (I + K/2) V,

with E[eta eta^T] = C. K is skew, so |V+| = |V| (energy). q and g have zero
sums over the particles, so momentum is kept. The correction in a* makes the
one-step mean equal h A + o(h): E[K^2/2] V contributes h (C g - tr(C) g)/(2d),
and E[K] V = h a* because V^T a* = 0.
"""
import torch


def drift_lift(v, A, trace, apply):
    """Return (g, d, a*, dead) for groups v of shape (B, n, 3). `apply` maps (B, n, 3) to C x.

    g = -A needs no extra work: A is already known, sums to zero over the
    particles, and V^T A = -tr(C)/2 gives d = tr(C)/2 > 0. For an exact operator
    a* = C A / tr(C). The general formula is kept because the Ewald operator
    meets these identities only approximately.

    A group with zero drift and zero trace is dead and is left unchanged. An
    active group with d <= 0 (or d tiny relative to |V| |g|) raises an error.
    """
    g = -A
    d = (v*g).sum((1, 2))
    scale = v.norm(dim=(1, 2)) * g.norm(dim=(1, 2))
    dead = (trace.abs() <= 1e-28) & (A.norm(dim=(1, 2)) <= 1e-28)
    if bool(((~dead) & (d <= 1e-14*scale.clamp_min(1.))).any()):
        raise RuntimeError('nonpositive or ill-conditioned lift denominator V^T g')
    d = torch.where(dead, torch.ones_like(d), d)
    a = A - (apply(g) - trace[:, None, None]*g) / (2*d[:, None, None])
    return g, d, a, dead


def cayley(v, q, g, d, dead=None):
    """V+ = Cay(K) V for K = (q g^T - g q^T)/d, by a 2x2 Woodbury solve.

    K = U Z^T with U = [q, -g]/d and Z = [g, q], so
    (I - K/2)^{-1} = I + (U/2)(I - Z^T U/2)^{-1} Z^T. Below, U holds U/2.
    """
    b = v.shape[0]
    vf, qf, gf = v.reshape(b, -1), q.reshape(b, -1), g.reshape(b, -1)
    rhs = vf + 0.5*((qf*(gf*vf).sum(1, keepdim=True) - gf*(qf*vf).sum(1, keepdim=True)) / d[:, None])
    U = torch.stack((qf, -gf), dim=2) / (2.0*d)[:, None, None]
    Z = torch.stack((gf, qf), dim=2)
    small = torch.eye(2, device=v.device, dtype=v.dtype)[None] - Z.transpose(1, 2) @ U
    coeff = torch.linalg.solve(small, torch.einsum('bnk,bn->bk', Z, rhs)[..., None])
    dv = (rhs + (U @ coeff)[..., 0] - vf).reshape_as(v)
    if dead is not None:
        dv = torch.where(dead[:, None, None], torch.zeros_like(dv), dv)
    return v + dv
