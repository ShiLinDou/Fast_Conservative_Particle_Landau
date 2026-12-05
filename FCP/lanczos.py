"""Block-preconditioned Lanczos factor of the covariance: eta = M^{1/2} H^{1/2} xi.

With M = blockdiag(C_11, ..., C_NN) (the 3x3 diagonal blocks) and H = M^{-1/2} C M^{-1/2},
C = M^{1/2} H M^{1/2}, so eta = M^{1/2} H^{1/2} xi has E[eta eta^T] = C. H is well
conditioned (0 <= H <= 2I for an exact pair operator), so the Krylov approximation of
H^{1/2} xi = H^{-1/2} (H xi) converges fast (typically rank 16, against about 80 for
C^{1/2} xi). One H action costs one C action and two O(N) block products.

Positive part. The Ewald C is only approximately PSD. Negative Ritz values of H are
dropped (never replaced by small positive values, since an inverse root is applied to
b = H xi). The dropped part, mapped back to C, must stay within BUDGET.

Stopping. At the checked ranks, eta is compared with the previous checked rank, raw and
projected by P = I - g V^T/d, on all particles (tol 8e-5) and on subsets (tol 8e-4): the
fastest 3% and, if labels are given, the labelled and unlabelled particles. Two
consecutive passes accept, so with checks 8, 12, 16, ... the smallest rank is 16.
Reaching max_rank raises. audit=True recomputes eta at two fixed reference ranks.
"""
import math

import torch

LANCZOS = dict(
    checks=[8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256],
    max_rank=256, consecutive=2,
    all_tolerance=8e-5, subset_tolerance=8e-4,
    audit_ranks={'coulomb': [384, 512], 'maxwell': [128, 192]},
    audit_all_tolerance=1e-4, audit_subset_tolerance=1e-3,
)
BUDGET = dict(
    negative_ritz=1e-4,          # most negative Ritz value of H / max |Ritz|, per check
    negative_trace=1e-8,         # dropped trace / tr(C)
    effective_trace=1e-8,        # dropped trace visible to the lift (projected) / tr(C)
    drift=1e-6,                  # drift change the dropped part would require / |A|
)
MAXWELL_NEGATIVE_RITZ = 1e-10    # the Maxwell operator is exact: only roundoff is allowed


def block_factors(blocks, floor=1e-8):
    """M^{1/2} and M^{-1/2} as (N, 3, 3) blocks, with eigenvalues floored at floor * block max.

    Any SPD M gives an exact factorization, so the floor only affects preconditioning.
    """
    D = .5*(blocks + blocks.transpose(1, 2))
    lam, V = torch.linalg.eigh(D.cpu())        # CPU: batched CUDA eigh of N small blocks needs a huge workspace
    lam, V = lam.to(D.device), V.to(D.device)
    top = lam[:, -1:]
    zero = top[:, 0] <= torch.finfo(D.dtype).tiny
    base = torch.where(zero[:, None], torch.ones_like(top), top)
    used = torch.where(zero[:, None], torch.ones_like(lam), torch.maximum(lam, floor*base))
    half = V @ (used.sqrt()[..., None] * V.transpose(1, 2))
    inv_half = V @ (used.rsqrt()[..., None] * V.transpose(1, 2))
    info = dict(zero_blocks=int(zero.sum()), floored_blocks=int(((lam < floor*base) & ~zero[:, None]).any(1).sum()),
                min_block_ratio=float((lam[:, 0]/base[:, 0]).min()))
    return half, inv_half, info


def block_matvec(B, x):
    """Apply (N, 3, 3) blocks to a flat (3N,) vector or to (3N, k) columns."""
    if x.ndim == 1:
        return (B @ x.reshape(-1, 3, 1)).reshape(-1)
    return (B @ x.reshape(len(B), 3, x.shape[1])).reshape(3*len(B), x.shape[1])


def subsets(v, labels=None):
    """Particle subsets on which the stopping and audit tolerances are checked."""
    out = {'all': torch.ones(len(v), dtype=torch.bool, device=v.device)}
    fast = torch.zeros_like(out['all'])
    fast[torch.topk((v - v.mean(0)).square().sum(1), max(1, math.ceil(.03*len(v)))).indices] = True
    out['fast3'] = fast
    if labels is not None:
        out.update(labelled=labels, unlabelled=~labels)
    return out


def relative(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def errors(a, b, v, g, d, masks):
    """Relative differences of raw and lift-projected eta on each subset."""
    a, b = a.reshape_as(v), b.reshape_as(v)
    pa, pb = a - g*(v*a).sum()/d, b - g*(v*b).sum()/d
    return {f'{kind}_{name}': relative(x[mask], y[mask])
            for kind, x, y in [('raw', a, b), ('projected', pa, pb)] for name, mask in masks.items() if bool(mask.any())}


def passes(err, all_tol, subset_tol):
    return all(x <= (all_tol if k.endswith('_all') else subset_tol) for k, x in err.items())


def lanczos_factor(apply, xi, half, inv_half, v, g, d, masks, settings, *, rank=None, negative_limit):
    """eta ~ M^{1/2} H_+^{1/2} xi by Lanczos on H, with an adaptive rank or a fixed `rank`."""
    applyH = lambda x: block_matvec(inv_half, apply(block_matvec(inv_half, x)))
    limit = int(rank or settings['max_rank'])
    checks = set(settings['checks'] + [limit])
    b = applyH(xi)
    bn = b.norm()
    if float(bn) == 0:
        return torch.zeros_like(xi), dict(rank=0, actions=1, history=[], negative_ritz_peak=0., dropped_trace=0.,
                                          dropped_effective_trace=0., drift_repair=0.)
    Q = torch.empty((limit, xi.numel()), device=xi.device, dtype=xi.dtype)
    q, old, oldbeta = b/bn, torch.zeros_like(b), 0.
    alphas, betas, history, previous, streak = [], [], [], None, 0
    for j in range(limit):
        Q[j].copy_(q)
        z = applyH(q) - oldbeta*old
        alpha = torch.dot(q, z)
        z = z - alpha*q
        Qm = Q[:j + 1]
        for _ in range(2):                      # full reorthogonalisation, twice
            z = z - Qm.T @ (Qm @ z)
        beta = z.norm()
        alphas.append(alpha)
        m, breakdown = j + 1, float(beta) < 1e-12
        if m in checks or breakdown:
            T = torch.diag(torch.stack(alphas))
            if m > 1:
                off = torch.stack(betas[:m - 1])
                T = T + torch.diag(off, 1) + torch.diag(off, -1)
            lam, Z = torch.linalg.eigh(T)
            scale = lam.abs().max().clamp_min(torch.finfo(lam.dtype).tiny)
            negative, pos = lam < -scale*1e-12, lam > scale*1e-12
            rel_negative = float((-lam.min()).clamp_min(0) / scale)
            if rel_negative > negative_limit:
                raise RuntimeError(f'negative Ritz value {rel_negative:g} of H exceeds the limit {negative_limit:g}')
            inv = torch.zeros_like(lam)
            inv[pos] = lam[pos].rsqrt()
            eta = block_matvec(half, bn*(Qm.T @ (Z @ (inv*Z[0]))))
            row = dict(rank=m, min_ritz=float(lam.min()), max_abs_ritz=float(scale), negative_relative=rel_negative)
            if previous is not None:
                err = errors(eta, previous, v, g, d, masks)
                row.update(err)
                streak = streak + 1 if passes(err, settings['all_tolerance'], settings['subset_tolerance']) else 0
            history.append(row)
            previous = eta
            if rank is None and (streak >= settings['consecutive'] or breakdown):
                break
        if breakdown:
            break
        betas.append(beta)
        old, q, oldbeta = q, z/beta, beta
    if rank is None and not (streak >= settings['consecutive'] or breakdown):
        raise RuntimeError(f'Lanczos did not converge by rank {limit}')
    # Dropped negative part of H in C-space: Delta = W diag(w) W^T, W = M^{1/2} Q Z_neg.
    W = block_matvec(half, Qm.T @ Z[:, negative])
    wneg, gf, vf = -lam[negative], g.flatten(), v.flatten()
    delta = lambda x: W @ (wneg*(W.T @ x))
    tr, dg, dv = (wneg*W.square().sum(0)).sum(), delta(gf), delta(vf)
    projected = W - gf[:, None]*(vf @ W)[None, :]/d
    # change of the O(h) drift E[K^2 V/2] under C -> C + Delta, with a* left unchanged
    drift = (dg - tr*gf)/(2*d) - (gf.square().sum()*dv - gf*(gf @ dv))/(2*d*d)
    return eta, dict(rank=m, actions=m + 1, history=history,
                     negative_ritz_peak=max(r['negative_relative'] for r in history),
                     dropped_trace=float(tr), dropped_effective_trace=float((wneg*projected.square().sum(0)).sum()),
                     drift_repair=float(drift.norm()))


def sample(apply, xi, blocks, v, g, d, *, kernel='coulomb', labels=None, settings=LANCZOS, budget=BUDGET,
           block_floor=1e-8, audit=False):
    """Correlated noise eta with E[eta eta^T] ~ C, and its diagnostics.

    `apply` is x -> C x on flat (3N,) vectors, `blocks` the (N, 3, 3) diagonal blocks.
    """
    half, inv_half, pinfo = block_factors(blocks, block_floor)
    masks = subsets(v, labels)
    limit = budget['negative_ritz'] if kernel == 'coulomb' else MAXWELL_NEGATIVE_RITZ
    run = lambda rank=None: lanczos_factor(apply, xi, half, inv_half, v, g, d, masks, settings,
                                           rank=rank, negative_limit=limit)
    eta, info = run()
    info['preconditioner'] = pinfo
    if audit:
        ranks = [min(r, 3*len(v)) for r in settings['audit_ranks'][kernel]]
        refs = [run(r) for r in ranks]
        error = errors(eta, refs[1][0], v, g, d, masks)
        stable = errors(refs[0][0], refs[1][0], v, g, d, masks)
        ok = (passes(error, settings['audit_all_tolerance'], settings['audit_subset_tolerance'])
              and passes(stable, settings['audit_all_tolerance']/10, settings['audit_subset_tolerance']/10))
        info.update(audit_ranks=ranks, audit_errors=error, reference_errors=stable, audit_pass=ok,
                    actions=info['actions'] + sum(r[1]['actions'] for r in refs))
        for key in ['negative_ritz_peak', 'dropped_trace', 'dropped_effective_trace', 'drift_repair']:
            info[key] = max(info[key], *(r[1][key] for r in refs))
        if not ok:
            raise RuntimeError(f'Lanczos audit failed: {error}, {stable}')
    return eta, info


def check_budget(info, trace_C, A, budget=BUDGET):
    """Relative size of the dropped negative spectrum. Raises if over budget."""
    trace = max(abs(trace_C), 1e-30)
    metrics = dict(negative_trace=info['dropped_trace']/trace,
                   effective_trace=info['dropped_effective_trace']/trace,
                   drift=info['drift_repair']/max(float(A.norm()), 1e-30))
    if any(value > budget[key] for key, value in metrics.items()):
        raise RuntimeError(f'positive-part perturbation over budget: {metrics}')
    info.update({key + '_relative': value for key, value in metrics.items()})
    return info
