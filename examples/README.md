# examples

The particle simulations of the first three tests of the paper. Each script is self-contained:
it samples the initial law, runs `FullCayley` with the paper's Ewald parameters
(`split=1.0, mesh=1.25, mu_rc=3.5`) and records the observables of the test. The scripts run from
the repository without installing the package.

| Script | Initial law | Recorded |
|---|---|---|
| [anisotropic.py](anisotropic.py) | $\mathcal N(0,\operatorname{diag}(4,4,1))$, up to $t=120$ | the directional temperatures and the smoothed entropy |
| [bimodal.py](bimodal.py) | product-bimodal, on each axis $\tfrac12\mathcal N(2,0.25)+\tfrac12\mathcal N(-2,0.25)$, up to $t=40$ | Gaussian windows at the four peaks and the centre of the $(v_x,v_z)$ plane |
| [rosenbluth.py](rosenbluth.py) | a hollow shell, $\propto\exp(-(\lvert v\rvert-2)^2/(2\cdot0.5^2))$, up to $t=40$ | windows at the centre and at the initial shell |

```bash
python examples/anisotropic.py                  # seed 9400 on the GPU
python examples/bimodal.py --seed 9401 --dt 0.04
python examples/rosenbluth.py --help            # all options
```

The defaults are the paper's: $N=64000$, $h=0.02$ and seed 9400. The paper averages seeds
9400–9407, and for these seeds the initial clouds are those of its runs. `--n`, `--dt`, `--T`,
`--seed`, `--device`, the record interval, the snapshot times and the Ewald parameters can be
changed on the command line.

## Output

By default in `results/<test>_N<n>_dt<dt>_seed<seed>/`:

- `observables.csv`: one row per record time with the observables of the test, the kinetic
  energy, the momentum, their changes since $t=0$, and the Lanczos rank.
- `clouds.npz`: the particles at the snapshot times, under keys such as `t0` and `t2`.
- `run.json`: the settings, the seeds, the operator check, the Lanczos ranks and the median time
  per step.

## Cost

On an A100 at $N=64000$ a step takes about 0.9 s for the anisotropic and bimodal tests and 0.7 s
for the Rosenbluth test, so the anisotropic run takes about 1.5 hours and the other two about half
an hour each. `--device cpu` works for short checks, at about 5 s per step for $N=8000$.
