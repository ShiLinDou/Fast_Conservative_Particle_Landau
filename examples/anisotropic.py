"""Anisotropic relaxation, the first test of the paper.

Initial law N(0, diag(4, 4, 1)), equilibrium temperature T_eq = 3. Recorded: the directional
temperatures T_x, T_y, T_z, which are centred second moments, T_perp = (T_x + T_y)/2, T_par = T_z,
the smoothed entropy S_h, the kinetic energy and the momentum. The defaults are the paper's run:
N = 64000, h = 0.02 up to t = 120, with its Ewald parameters.

Output in results/anisotropic_N<n>_dt<dt>_seed<seed>/: observables.csv with one row per record
time, clouds.npz with the particles at --snap-times, and run.json with the settings.

    python examples/anisotropic.py
"""
import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # run without installing the package
import FCP
from FCP import FullCayley, check_operator

SEED_ROOT = 23
ENTROPY_BOX = 10.0       # the mesh covers [-10, 10]^3
ENTROPY_CELLS = 80
ENTROPY_WIDTH = 0.4      # delta


def sample(n, rng):
    return np.stack([rng.normal(0.0, 2.0, n), rng.normal(0.0, 2.0, n), rng.normal(0.0, 1.0, n)], axis=1)


def smoothed_entropy(v, delta=ENTROPY_WIDTH, vmax=ENTROPY_BOX, cells=ENTROPY_CELLS):
    """S_h = dv^3 sum_k rho_k log rho_k.

    The masses 1/N are deposited linearly on cells^3 cells of [-vmax, vmax]^3, and the density is
    smoothed by a normalised Gaussian of standard deviation delta, truncated at 4 delta.
    """
    dv = 2.0 * vmax / cells
    x = (v + vmax) / dv - 0.5
    base = np.floor(x).astype(np.int64)
    frac = x - base
    mass = np.zeros(cells**3)
    for corner in itertools.product((0, 1), repeat=3):
        idx = base + corner
        w = np.prod(np.where(corner, frac, 1.0 - frac), axis=1) / len(v)
        inside = np.all((idx >= 0) & (idx < cells), axis=1)
        mass += np.bincount(np.ravel_multi_index(idx[inside].T, (cells,)*3), w[inside], minlength=cells**3)

    s = delta / dv
    r = int(np.ceil(4.0 * s))
    d = np.arange(cells)[:, None] - np.arange(cells)[None, :]
    taps = np.exp(-0.5 * (np.arange(-r, r + 1) / s)**2)
    kernel = np.where(np.abs(d) <= r, np.exp(-0.5 * (d / s)**2), 0.0) / taps.sum()
    rho = mass.reshape((cells,)*3) / dv**3
    for axis in range(3):
        rho = np.moveaxis(np.tensordot(kernel, rho, axes=(1, axis)), 0, axis)
    rho = rho[rho > 0]
    return float(np.sum(rho * np.log(rho)) * dv**3)


def observe(v):
    d = v - v.mean(0)
    tx, ty, tz = (float(np.mean(d[:, i]**2)) for i in range(3))
    return dict(T_x=tx, T_y=ty, T_z=tz, T_perp=0.5 * (tx + ty), T_par=tz, entropy=smoothed_entropy(v))


def seeds(seed):
    """Independent seeds of the initial cloud and of the noise for one run seed."""
    a, b = np.random.SeedSequence([SEED_ROOT, seed]).generate_state(2, dtype=np.uint64)
    return int(a % (2**63 - 1)), int(b % (2**63 - 1))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n', type=int, default=64000)
    p.add_argument('--dt', type=float, default=0.02)
    p.add_argument('--T', type=float, default=120.0, help='final time')
    p.add_argument('--seed', type=int, default=9400, help='the paper averages seeds 9400-9407')
    p.add_argument('--device', default='cuda')
    p.add_argument('--record-every', type=float, default=1.0)
    p.add_argument('--snap-times', default='0,10,40,120', help='times at which the particles are saved')
    p.add_argument('--split', type=float, default=1.0, help='c_mu of the paper')
    p.add_argument('--mesh', type=float, default=1.25, help='mu h = 0.495, as in the paper')
    p.add_argument('--mu-rc', type=float, default=3.5, help='s = mu rc of the paper')
    p.add_argument('--eps', type=float, default=1e-3, help='kernel regularisation')
    p.add_argument('--out', default=None, help='output folder')
    return p.parse_args()


def main():
    a = parse_args()
    steps, every, report = round(a.T / a.dt), round(a.record_every / a.dt), max(1, round(10.0 / a.dt))
    snaps = {round(float(t) / a.dt) for t in a.snap_times.split(',') if t.strip()}
    out = Path(a.out or f'results/anisotropic_N{a.n}_dt{a.dt:g}_seed{a.seed}')
    out.mkdir(parents=True, exist_ok=True)

    cloud_seed, noise_seed = seeds(a.seed)
    x = sample(a.n, np.random.default_rng(cloud_seed))
    v = torch.as_tensor(x - x.mean(0), device=a.device)              # zero momentum
    gen = torch.Generator(device=a.device).manual_seed(noise_seed)
    solver = FullCayley(a.n, a.device, eps=a.eps, split=a.split, mesh=a.mesh, mu_rc=a.mu_rc)
    check = check_operator(solver, v)
    errors = {k: float(e) for k, e in check['errors'].items()}
    print('operator check', 'passed' if check['passed'] else 'FAILED', {k: f'{e:.1e}' for k, e in errors.items()},
          flush=True)

    clouds, seconds, ranks = {}, [], {}
    with open(out / 'observables.csv', 'w', newline='') as f:
        writer = None
        for k in range(steps + 1):
            rank = 0
            if k > 0:
                t0 = time.perf_counter()
                v, info = solver.step(v, a.dt, generator=gen, audit=(k == 1))
                if v.is_cuda:
                    torch.cuda.synchronize(v.device)
                if k > 1:                    # the first step builds the kernel tables and is audited
                    seconds.append(time.perf_counter() - t0)
                rank = info['rank']
                ranks[rank] = ranks.get(rank, 0) + 1
            if k % every and k not in snaps and k != steps:
                continue

            x = v.cpu().numpy()
            obs = observe(x)
            energy, momentum = 0.5 * np.mean(np.sum(x * x, axis=1)), x.mean(0)
            if k == 0:
                energy0, momentum0 = energy, momentum
            row = dict(step=k, t=round(k * a.dt, 10), **obs, energy=float(energy),
                       momentum_x=float(momentum[0]), momentum_y=float(momentum[1]), momentum_z=float(momentum[2]),
                       energy_change=float(energy - energy0),
                       momentum_change=float(np.linalg.norm(momentum - momentum0)), rank=rank)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if k in snaps:
                clouds[f"t{row['t']:g}"] = x
                np.savez_compressed(out / 'clouds.npz', **clouds)
            if k % report == 0 or k == steps:
                speed = f'  {np.median(seconds):.2f} s/step' if seconds else ''
                print(f"t={row['t']:g} " + ' '.join(f'{c} {val:.6g}' for c, val in obs.items())
                      + f"  dE {row['energy_change']:.1e} dP {row['momentum_change']:.1e}{speed}", flush=True)

    meta = dict(example='anisotropic', config=vars(a), cloud_seed=cloud_seed, noise_seed=noise_seed,
                operator_check=dict(passed=bool(check['passed']), errors=errors),
                lanczos_ranks={str(r): c for r, c in sorted(ranks.items())},
                median_step_seconds=float(np.median(seconds)) if seconds else None,
                device=torch.cuda.get_device_name(v.device) if v.is_cuda else 'cpu', FCP=FCP.__version__)
    (out / 'run.json').write_text(json.dumps(meta, indent=1))
    print('done:', out)


if __name__ == '__main__':
    main()
