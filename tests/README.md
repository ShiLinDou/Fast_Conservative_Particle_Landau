# tests

Checks against dense references, on the CPU. The whole suite takes 10 to 20 minutes with 4 threads
(set in [helpers.py](helpers.py)), depending on the CPU.

```bash
python -m pytest tests
```

| File | What it checks |
|---|---|
| [test_pair_cayley.py](test_pair_cayley.py) | the identities of the exact pair operator, the covariance of the pair noise, the Cayley map against a dense solve and its conservation, the Maxwell operator against pair sums, coupled noise |
| [test_lanczos.py](test_lanczos.py) | the preconditioned Lanczos factor against the dense factor, a full Maxwell step against a dense step |
| [test_ewald.py](test_ewald.py) | a Coulomb step with `check_operator`, the audit and conservation, the closed-form multiplier against quadrature, the soft truncation, the B-spline orders, the influence function and the box ladder |
| [test_tuning.py](test_tuning.py) | the error estimates and bound, and parameter choices that meet their tolerance |

[helpers.py](helpers.py) holds shared helpers. A test file also runs on its own:
`python tests/test_ewald.py`.
