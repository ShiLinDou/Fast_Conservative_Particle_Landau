"""Check the Ewald operator against exact pair sums on sampled rows.

This is a local check of one state, not a global error bound. Use it on the
initial state and on representative later states of a run.
"""
import torch

from .lanczos import relative


@torch.no_grad()
def exact_rows(v, ids, eps):
    """Exact A_i, C_ii and the map x -> (C x)_i for the rows `ids`."""
    u = v[ids, None] - v[None]
    r2 = u.square().sum(-1)
    s3 = (r2 + eps*eps).pow(1.5)
    eye = torch.eye(3, device=v.device, dtype=v.dtype)
    U = (r2[..., None, None]*eye - u[..., None]*u[..., None, :]) / s3[..., None, None]
    A = (-2*u/s3[..., None]).sum(1) / len(v)
    return A, U.sum(1)/len(v), lambda x: torch.einsum('pnij,pnj->pi', U, x[ids, None] - x[None]) / len(v)


@torch.no_grad()
def check_operator(solver, v, labels=None, *, rows=16, probes=3, seed=930, tolerance=1e-4):
    """Relative errors of the drift, the diagonal blocks, C x and C g on sampled exact rows.

    Rows: `rows` random particles from each label pool, the `rows` fastest, and up
    to `rows` routed particles. Uses its own generator. 'Cg' is scaled by
    tr(C) |g| instead of |C g|: it is the error of the lift correction C g / tr(C)
    relative to |g| = |A|.
    """
    if solver.kernel != 'coulomb':
        raise ValueError('only the Ewald (Coulomb) operator is approximate')
    labels = torch.zeros(len(v), dtype=torch.bool, device=v.device) if labels is None else torch.as_tensor(labels, device=v.device)
    if labels.shape != (len(v),) or labels.dtype != torch.bool:
        raise ValueError('labels must be a boolean tensor of shape (N,)')
    gen = torch.Generator(device=v.device).manual_seed(seed)
    ids = []
    for mask in [~labels, labels]:
        pool = torch.where(mask)[0]
        ids.append(pool[torch.randperm(len(pool), generator=gen, device=v.device)[:rows]])
    ids.append(torch.topk(v.square().sum(1), min(rows, len(v))).indices)
    op = solver.build(v)
    ids.append(op.routed[:rows])
    ids = torch.unique(torch.cat(ids))
    A, D, apply = exact_rows(v, ids, solver.ewald.kw['eps'])
    err = dict(drift=relative(op.A[ids], A), diagonal=relative(op.blocks[ids], D))
    err['covariance'] = max(relative(op.apply(x.flatten()).reshape_as(v)[ids], apply(x))
                            for x in (torch.randn(v.shape, generator=gen, device=v.device, dtype=v.dtype) for _ in range(probes)))
    g = -op.A
    trace = op.blocks.diagonal(dim1=-2, dim2=-1).sum()
    err['Cg'] = float((op.apply(g.flatten()).reshape_as(v)[ids] - apply(g)).norm() / (trace*g[ids].norm()).clamp_min(1e-30))
    return dict(errors=err, passed=max(err.values()) <= tolerance, tolerance=tolerance, rows=len(ids), meta=op.meta)
