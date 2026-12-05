"""Product-bimodal relaxation, the second test of the paper.

Initial law: on each axis 0.5 N(2, 0.25) + 0.5 N(-2, 0.25), with variance 0.25. The temperatures
equal T_eq = 4.25 from the start, while the shape is far from Maxwellian. Recorded: the windows

    W_c(v) = exp(-|(v_x, v_z) - c|^2 / (2 w^2)),   w = 0.5,

at the four peaks c in {-2, 2}^2, their mean `peak`, and at the centre c = (0, 0), the kinetic
energy and the momentum. The defaults are the paper's run: N = 64000, h = 0.02 up to t = 40, with
its Ewald parameters. The paper's convergence studies vary --dt and --n.

Output in results/bimodal_N<n>_dt<dt>_seed<seed>/: observables.csv with one row per record time,
clouds.npz with the particles at --snap-times, and run.json with the settings.

    python examples/bimodal.py
    python examples/bimodal.py --dt 0.04 --T 5
"""
import argparse
import csv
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
WIDTH = 0.5
PEAKS = {'peak_pp': (2.0, 2.0), 'peak_pm': (2.0, -2.0), 'peak_mp': (-2.0, 2.0), 'peak_mm': (-2.0, -2.0)}


def sample(n, rng):
    signs = rng.integers(0, 2, (n, 3)) * 2 - 1
    return signs * 2.0 + rng.normal(0.0, 0.5, (n, 3))


def window(v, c):
    r2 = (v[:, 0] - c[0])**2 + (v[:, 2] - c[1])**2
    return float(np.mean(np.exp(-r2 / (2 * WIDTH**2))))


def observe(v):
    out = {k: window(v, c) for k, c in PEAKS.items()}
    out['peak'] = sum(out.values()) / len(PEAKS)
    out['center'] = window(v, (0.0, 0.0))
    return out


def seeds(seed):
    """Independent seeds of the initial cloud and of the noise for one run seed."""
    a, b = np.random.SeedSequence([SEED_ROOT, seed]).generate_state(2, dtype=np.uint64)
    return int(a % (2**63 - 1)), int(b % (2**63 - 1))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n', type=int, default=64000)
    p.add_argument('--dt', type=float, default=0.02)
    p.add_argument('--T', type=float, default=40.0, help='final time')
    p.add_argument('--seed', type=int, default=9400, help='the paper averages seeds 9400-9407')
    p.add_argument('--device', default='cuda')
    p.add_argument('--record-every', type=float, default=1.0)
    p.add_argument('--snap-times', default='0,2,5,10,20,40', help='times at which the particles are saved')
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
    out = Path(a.out or f'results/bimodal_N{a.n}_dt{a.dt:g}_seed{a.seed}')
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

    meta = dict(example='bimodal', config=vars(a), cloud_seed=cloud_seed, noise_seed=noise_seed,
                operator_check=dict(passed=bool(check['passed']), errors=errors),
                lanczos_ranks={str(r): c for r, c in sorted(ranks.items())},
                median_step_seconds=float(np.median(seconds)) if seconds else None,
                device=torch.cuda.get_device_name(v.device) if v.is_cuda else 'cpu', FCP=FCP.__version__)
    (out / 'run.json').write_text(json.dumps(meta, indent=1))
    print('done:', out)


if __name__ == '__main__':
    main()
