"""Short-range Ewald part: the regularised pair kernel minus its long part.

With e = u/r, s^2 = r^2 + eps^2 and x = mu r,

    U_S(u) = a(r) I + (b(r) - a(r)) e e^T,     A_S(u) = f(r) e,
    a = r^2/s^3 - erf(x)/r,   b = -(2 mu/sqrt(pi)) exp(-x^2),
    f = -2 r/s^3 + 2 erf(x)/r^2 - 4 mu exp(-x^2)/(sqrt(pi) r),

so U_eps = U_S + U_L exactly. A cell list finds the pairs with r < rc. Each pair stores
only i, j, a and c = (b - a)/r^2, and

    (C_S x)_i = w sum_j U_S(u_ij)(x_i - x_j),    U_S(u) d = a d + c u (u . d).
"""
import math

import torch

SQRT_PI = math.sqrt(math.pi)


def long_radial(r, mu):
    """(erf(x)/r, g, exp(-x^2), r_safe) of the long kernel, finite at r = 0:
    g = 2 erf(x)/r^2 - 4 mu exp(-x^2)/(sqrt(pi) r) = -A_L(u).e, series for x < 1e-2."""
    r_safe = r.clamp_min(torch.finfo(r.dtype).tiny)
    x = mu * r
    x2 = x * x
    erf = torch.special.erf(x)
    exp = torch.exp(-x2)
    small = x < 1e-2
    erf_r = torch.where(small, (2.0*mu/SQRT_PI) * (1.0 - x2/3.0 + x2*x2/10.0), erf / r_safe)
    g = torch.where(small, (8.0*mu*mu/(3.0*SQRT_PI)) * x * (1.0 - 0.6*x2),
                    2.0*erf/(r_safe*r_safe) - 4.0*mu*exp/(SQRT_PI*r_safe))
    return erf_r, g, exp, r_safe


def short_radial(r, mu, eps):
    """(a, b, f, r_safe) of the regularised short kernel, by a series near r = 0."""
    erf_r, g, exp, r_safe = long_radial(r, mu)
    s2 = r*r + eps*eps
    s3 = s2 * torch.sqrt(s2)
    return r*r/s3 - erf_r, -(2.0*mu/SQRT_PI*exp), -2.0*r/s3 + g, r_safe


def cell_list_pairs(points, rc, chunk=8_000_000, max_cells=64_000_000):
    """All pairs i < j (as index tensors) with |v_i - v_j| < rc, on device."""
    n, dev = points.shape[0], points.device
    empty = torch.empty(0, dtype=torch.long, device=dev)
    if n < 2:
        return empty, empty
    lo = points.min(0).values
    extent = torch.clamp(points.max(0).values - lo, min=1e-12)
    cell = rc                   # cell side >= rc, grown only to bound the cell count
    dims = torch.clamp(torch.floor(extent / cell).long(), min=1)
    while int(dims.prod()) > max_cells:
        cell = cell * 1.25
        dims = torch.clamp(torch.floor(extent / cell).long(), min=1)
    nx, ny, nz = (int(d) for d in dims)
    ijk = torch.floor((points - lo) / (extent / dims)).long()
    for a, na in enumerate((nx, ny, nz)):
        ijk[:, a].clamp_(0, na - 1)
    order = torch.argsort((ijk[:, 0]*ny + ijk[:, 1])*nz + ijk[:, 2])
    cells = ((ijk[:, 0]*ny + ijk[:, 1])*nz + ijk[:, 2])[order]
    bounds = torch.arange(nx*ny*nz + 1, device=dev)
    start = torch.searchsorted(cells, bounds[:-1])
    count = torch.searchsorted(cells, bounds[1:]) - start
    sijk = ijk[order]
    out_i, out_j = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                gx, gy, gz = sijk[:, 0] + dx, sijk[:, 1] + dy, sijk[:, 2] + dz
                inside = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny) & (gz >= 0) & (gz < nz)
                slot = torch.nonzero(inside, as_tuple=True)[0]
                nbr = (gx[slot]*ny + gy[slot])*nz + gz[slot]
                cnt = count[nbr]
                keep = cnt > 0
                slot, nbr, cnt = slot[keep], nbr[keep], cnt[keep]
                if len(slot) == 0:
                    continue
                # ragged expansion of (slot, every member of its neighbour cell), chunked
                csum = torch.cumsum(cnt, 0)
                total = int(csum[-1])
                edges = torch.searchsorted(csum, torch.arange(chunk, total + chunk, chunk, device=dev).clamp(max=total))
                s0 = 0
                for s1 in edges.tolist():
                    s1 = min(s1 + 1, len(slot))
                    if s1 <= s0:
                        continue
                    cc = cnt[s0:s1]
                    me = torch.repeat_interleave(slot[s0:s1], cc)
                    other = (torch.repeat_interleave(start[nbr[s0:s1]], cc) + torch.arange(len(me), device=dev)
                             - torch.repeat_interleave(torch.cumsum(cc, 0) - cc, cc))
                    m = me < other
                    a, b = order[me[m]], order[other[m]]
                    sel = ((points[a] - points[b])**2).sum(1) < rc*rc
                    out_i.append(a[sel])
                    out_j.append(b[sel])
                    s0 = s1
    if not out_i:
        return empty, empty
    return torch.cat(out_i), torch.cat(out_j)


class ShortPairs:
    """Short-range pairs of one frozen state: coefficients and covariance action."""

    def __init__(self, points, weights, rc, mu, eps, chunk=8_000_000):
        self.points, self.chunk = points, int(chunk)
        self.i, self.j = cell_list_pairs(points, rc, chunk)
        n, npair = len(points), len(self.i)
        dev, dt = points.device, points.dtype
        self.D = torch.zeros((n, 3, 3), device=dev, dtype=dt)
        self.A = torch.zeros((n, 3), device=dev, dtype=dt)
        self.a = torch.empty(npair, device=dev, dtype=dt)
        self.c = torch.empty(npair, device=dev, dtype=dt)
        for s0 in range(0, npair, self.chunk):
            i, j = self.i[s0:s0 + self.chunk], self.j[s0:s0 + self.chunk]
            u = points[i] - points[j]
            r = torch.linalg.norm(u, dim=1)
            a, b, f, r_safe = short_radial(r, mu, eps)
            e = u / r_safe[:, None]
            U = (b - a)[:, None, None] * e[:, :, None] * e[:, None, :]
            U.diagonal(dim1=1, dim2=2).add_(a[:, None])
            self.D.index_add_(0, i, U * weights[j][:, None, None])
            self.D.index_add_(0, j, U * weights[i][:, None, None])
            f = f[:, None] * e
            self.A.index_add_(0, i, f * weights[j][:, None])
            self.A.index_add_(0, j, -f * weights[i][:, None])
            self.a[s0:s0 + self.chunk] = a
            self.c[s0:s0 + self.chunk] = torch.where(r > 0, (b - a) / (r*r), torch.zeros_like(r))
        self.u = None

    def __len__(self):
        return len(self.i)

    def store_u(self):
        """Keep u_ij (24 bytes per pair) instead of recomputing it in every action."""
        self.u = torch.empty((len(self), 3), device=self.points.device, dtype=self.points.dtype)
        for s0 in range(0, len(self), self.chunk):
            s1 = s0 + self.chunk
            self.u[s0:s1] = self.points[self.i[s0:s1]] - self.points[self.j[s0:s1]]

    def apply(self, x, weight):
        """(C_S x)_i for equal weights `weight`, by antisymmetric pair updates."""
        out = torch.zeros_like(x)
        for s0 in range(0, len(self), self.chunk):
            i, j = self.i[s0:s0 + self.chunk], self.j[s0:s0 + self.chunk]
            u = self.u[s0:s0 + self.chunk] if self.u is not None else self.points[i] - self.points[j]
            d = x[i] - x[j]
            term = self.a[s0:s0 + self.chunk, None] * d + (self.c[s0:s0 + self.chunk] * (u*d).sum(1))[:, None] * u
            term.mul_(weight)
            out.index_add_(0, i, term)
            out.index_add_(0, j, -term)
        return out
