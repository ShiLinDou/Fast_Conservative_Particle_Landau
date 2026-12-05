"""Exact pair operators.

For a group of n particles, u_ij = v_i - v_j and the pair kernel

    U(u) = (|u|^2 I - u u^T) / s^3,   s^3 = (|u|^2 + eps^2)^{3/2} (Coulomb) or 12 (Maxwell),

the drift, the covariance action and the diagonal blocks are

    A_i = (1/n) sum_j -2 u_ij / s^3,   (C x)_i = (1/n) sum_j U(u_ij)(x_i - x_j),   C_ii = (1/n) sum_j U(u_ij).

C is symmetric positive semidefinite, C V = 0, its rows sum to zero, and V^T A = -tr(C)/2.
"""
import math

import torch

MAXWELL = 1/12
KERNELS = ('coulomb', 'maxwell')


class PairOperator:
    """Dense exact operator of G independent groups, for v of shape (G, n, 3)."""

    def __init__(self, v, kernel='coulomb', eps=1e-3):
        if kernel not in KERNELS:
            raise ValueError(f'kernel must be one of {KERNELS}')
        self.v, self.n = v, v.shape[1]
        self.u = v[:, :, None] - v[:, None, :]
        self.r2 = self.u.square().sum(-1)
        self.s3 = (self.r2 + eps**2).pow(1.5) if kernel == 'coulomb' else torch.full_like(self.r2, 1/MAXWELL)
        self.A = (-2*self.u/self.s3[..., None]).sum(2) / self.n
        self.trace = (2*self.r2/self.s3).sum((1, 2)) / self.n

    def apply(self, x):
        dx = x[:, :, None] - x[:, None, :]
        return ((self.r2[..., None]*dx - self.u*(self.u*dx).sum(-1, keepdim=True)) / self.s3[..., None]).sum(2) / self.n

    def diagonal(self):
        eye = torch.eye(3, device=self.v.device, dtype=self.v.dtype)
        return ((self.r2[..., None, None]*eye - self.u[..., None]*self.u[..., None, :]) / self.s3[..., None, None]).sum(2) / self.n

    def noise(self, dw):
        """Pair noise eta with covariance h C, from dw of shape (G, n(n-1)/2, 3) with variance h.

        Each unordered pair gets one 3-d Gaussian dw_ij. Then omega_ij = u_ij x dw_ij / (|u_ij| s_ij^{3/2})
        and eta_i = n^{-1/2} sum_j omega_ij x u_ij. Each pair's contribution sums to zero
        (momentum) and is orthogonal to V (energy), and E[eta eta^T] = h C exactly.
        """
        i, j = torch.triu_indices(self.n, self.n, 1, device=self.v.device)
        den = (self.r2[:, i, j].sqrt() * self.s3[:, i, j].sqrt()).clamp_min(torch.finfo(self.v.dtype).tiny)
        pair = torch.cross(self.u[:, i, j], dw, dim=-1) / den[..., None]
        om = torch.zeros((len(dw), self.n, self.n, 3), device=self.v.device, dtype=self.v.dtype)
        om[:, i, j] = pair
        om[:, j, i] = pair
        return torch.cross(om, self.u, dim=-1).sum(2) / math.sqrt(self.n)


class MaxwellMoments:
    """Exact O(N) Maxwell operator of one group, from the moments of z = v - mean(v)."""

    def __init__(self, v):
        self.v, self.n = v, len(v)
        self.z = v - v.mean(0)
        self.r2 = self.z.square().sum(1)
        self.Q = self.z.T @ self.z / self.n
        self.s2 = self.r2.mean()
        self.A = -2*MAXWELL*self.z
        eye = torch.eye(3, device=v.device, dtype=v.dtype)
        self.D = MAXWELL*((self.r2 + self.s2)[:, None, None]*eye - self.z[:, :, None]*self.z[:, None, :] - self.Q)
        self.trace = self.D.diagonal(dim1=-2, dim2=-1).sum()

    def apply(self, x):
        shape = x.shape
        y = x.reshape_as(self.v)
        y = y - y.mean(0)
        M = y.T @ self.z / self.n
        b0 = (self.r2[:, None]*y - self.z*(self.z*y).sum(1)[:, None]).mean(0)
        B = b0 - 2*self.z@M.T + self.z*torch.trace(M) + self.z@M
        return ((self.D @ y[:, :, None])[:, :, 0] - MAXWELL*B).reshape(shape)
