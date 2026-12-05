"""Ewald parameters and the ladder of free-space boxes.

A Gaussian screening parameter mu splits the pair kernel into a short part, summed over
pairs closer than rc, and a smooth long part, a free-space FFT convolution on a padded
grid. The pair count and the grid size both grow like N, so an action costs O(N log N), with

    mu = 1.1 split (N/1000)^(1/3),     rc = mu_rc/mu,
    h  = h_ref mu_ref/mu,              h_ref = 18/round(32 split mesh).

A larger `split` means fewer pairs and a larger grid, while `mesh` refines only the grid,
mu h ~ 0.62/mesh. The defaults SPLIT, MESH, MU_RC are tuning.choose_parameters(n, 1e-4).

Boxes. The physical box [-L, L]^3 sits in an FFT box of side 6L. The levels
L_k = 1.25^k L_0, k = 0, 1, 2, let the grid follow the cloud.
  box='sigma'   Default. L_0 holds BOX_MARGIN times the expected bounding-box diagonal of
                a Maxwellian whose rms velocity per axis is the cloud's sigma, which the
                dynamics conserves. L_0 >= h/tuning.taper_eta keeps the taper resolved.
                L is rounded up so that 2L/h is 5-smooth, so all levels share h.
  box='fixed'   L_0 = 9, with h rounded instead.

Truncation of the long kernel:
  'soft'   Default. A smooth Gevrey taper from 1 at R0 = (3 - TAPER/2) L to 0 at
           R1 = (3 + TAPER/2) L.
  'hard'   A sharp cut at R0 = R1 = 2 sqrt(3) L.

Every pair of the bulk cloud must be closer than R0, and the padded convolution must not
wrap, so the admissible cloud diameter is min(R0, 6L - R1 - order h) minus a margin.
"""
import math
from dataclasses import dataclass

REF_N = 1000
REF_MU = 1.1
REF_BOX = 9.0
REF_CELLS = 32           # cells across [-REF_BOX, REF_BOX] at split = mesh = 1
REF_QUAD = 192
PADDING = 2.0            # FFT side = 2 (1 + PADDING) L
LEVEL_RATIO = 1.25
LEVELS = 3
TAPER = 0.5              # soft truncation: taper width R1 - R0, in units of L
TRUNCATIONS = ('soft', 'hard')
BOX_MODES = ('sigma', 'fixed')
BOX_MARGIN = 1.1         # 'sigma' box: level 0 holds 1.1 x the equilibrium bulk diameter
SPLIT, MESH, MU_RC = 1.25, 1.6, 3.0     # choose_parameters(n, 1e-4) for every N (mu h ~ 0.39, s = 3)


def smooth5(k):
    """Smallest 5-smooth integer >= k (fast FFT sizes)."""
    k = max(1, int(k))
    while True:
        t = k
        for q in (2, 3, 5):
            while t % q == 0:
                t //= q
        if t == 1:
            return k
        k += 1


@dataclass(frozen=True)
class Grid:
    L: float          # physical half-width
    mu: float         # screening parameter
    rc: float         # short-range cutoff
    p: int            # FFT nodes per axis
    side: float       # FFT box side, 6L
    h: float          # mesh spacing side/p
    quad: int         # Gauss-Legendre nodes of the radial integrals (multipliers='quadrature')
    radius: float     # outer radius R1: the truncated long kernel vanishes from here on
    inner: float      # inner radius R0: the kernel is untruncated up to here (= radius for 'hard')
    order: int = 4    # B-spline assignment order (stencil order^3 nodes), 4 = PCS4


def fixed_box_half_width(level):
    """L of box level `level` on the fixed ladder: 9 * 1.25^level."""
    return REF_BOX * LEVEL_RATIO**level


def truncation_radii(L, truncation):
    """(R0, R1) of the long-kernel truncation on a box of half-width L."""
    if truncation == 'soft':
        return (3.0 - 0.5*TAPER) * L, (3.0 + 0.5*TAPER) * L
    if truncation == 'hard':
        return 2.0 * math.sqrt(3.0) * L, 2.0 * math.sqrt(3.0) * L
    raise ValueError(f'truncation must be one of {TRUNCATIONS}')


def unit_diameter(n):
    """Expected bounding-box diagonal of n samples of the unit-temperature Maxwellian:
    2 sqrt(3) times the expected maximum of n standard normals (Gumbel asymptotics).
    14.9 at n = 64000, 16.9 at n = 10^6."""
    a = math.sqrt(2.0*math.log(max(n, 3)))
    return 2.0*math.sqrt(3.0) * (a - (math.log(math.log(max(n, 3))) + math.log(4.0*math.pi))/(2.0*a) + 0.5772156649/a)


def sigma_box_half_width(n, sigma, *, split=SPLIT, mesh=MESH, truncation='soft', order=4, eta=None, margin=BOX_MARGIN):
    """L_0 of the 'sigma' box: the smallest half-width whose admissible diameter is
    margin * sigma * unit_diameter(n), at least h/eta when eta is given, and rounded up
    so that 2 L_0/h is 5-smooth (h does not depend on L)."""
    g = grid(n, 0, split=split, mesh=mesh, truncation=truncation, order=order, snap=False, box=1.0)  # h exactly
    rho = grid(n, 0, split=1.0, mesh=1.0, snap=False).h
    r0, r1 = truncation_radii(1.0, truncation)
    d = margin * sigma * unit_diameter(n)
    L = max((d + rho)/r0, (d + order*g.h + rho)/(2.0*(1.0 + PADDING) - r1))
    if eta is not None:
        L = max(L, g.h/eta)
    return 0.5 * smooth5(int(math.ceil(2.0*L/g.h - 1e-9))) * g.h


def grid(n, level, *, split=SPLIT, mesh=MESH, mu_rc=MU_RC, truncation='soft', order=4, snap=True, box=None):
    """Ewald grid for n particles on box level `level`.

    box=None   fixed ladder: L = 9 * 1.25^level, h rounded so that 2L/h is 5-smooth.
    box=L_0    L = L_0 * 1.25^level, rounded up so that 2L/h is 5-smooth, h unchanged.
    snap=False rounds to a whole number of cells only.
    """
    L = fixed_box_half_width(level) if box is None else box * LEVEL_RATIO**level
    m_ref = int(round(REF_CELLS * split * mesh))
    quad_ref = int(round(REF_QUAD * split * mesh))
    mu_ref = REF_MU * split
    h_ref = 2.0 * REF_BOX / m_ref
    quad_per_node = quad_ref / int(round((1.0 + PADDING) * m_ref))
    mu = mu_ref * (float(n) / REF_N) ** (1.0 / 3.0)
    h = mu_ref * h_ref / mu
    if box is None:
        m = int(math.ceil(2.0 * L / h))
        if snap:
            m = smooth5(m)
    else:
        m = int(math.ceil(2.0 * L / h - 1e-9))
        if snap:
            m = smooth5(m)
        L = 0.5 * m * h
    p = int(round((1.0 + PADDING) * m))
    side = 2.0 * (1.0 + PADDING) * L
    r0, r1 = truncation_radii(L, truncation)
    return Grid(L=L, mu=mu, rc=mu_rc / mu, p=p, side=side, h=side / p,
                quad=int(math.ceil(quad_per_node * p)), radius=r1, inner=r0, order=order)


def admissible_diameter(n, level, *, split=SPLIT, mesh=MESH, truncation='soft', order=4, box=None):
    """Largest cloud diameter d that the level represents exactly in free space:

        R0 > d + rho                (every pair sees the untruncated kernel)
        6L >= d + R1 + order h + rho  (the padded convolution does not wrap)

    with the unsnapped spacing h and the margin rho = h of the split = mesh = 1 level-0 grid.
    """
    g = grid(n, level, split=split, mesh=mesh, truncation=truncation, order=order, snap=False, box=box)
    rho = grid(n, 0, split=1.0, mesh=1.0, snap=False).h
    return max(0.0, min(g.inner - rho, g.side - g.radius - order * g.h - rho))
