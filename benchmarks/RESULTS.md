# Single-population benchmark results

- Date: 2026-12-20
- Machine: Apple M2 Pro, 12 cores; macOS 27.2.1
- Software: Python 3.13.3, PyMC 6.3.1, PyTensor 3.3.8, nutpie 0.16.11
- Command: `uv run python benchmarks/single_population.py`
- Setup: 15,000 SNe (data seed 0, linear truth), `FlatLambdaCDM`, Normal populations for x1 and c with linear c, 32 quadrature nodes, `sample(draws=500, tune=500, chains=4)` with nutpie (seed 1)

| Theory (x1 / c) | Compile (s) | logp+grad (ms) | Sample wall (s) | Max R-hat | Min bulk ESS | Divergences | Peak RSS (GB) |
|---|---|---|---|---|---|---|---|
| Linear / Linear | 11.3 | 35.0 | 301.8 | 1.003 | 1028 | 0 | 1.20 |
| BrokenLinear (fitted break) / Linear (see note) | 9.6 | 45.0 | 754.8 | 1.026 | 197 | 32 | 1.24 |
| Quadratic (quadrature) / Linear | 11.2 | 70.8 | 676.5 | 1.007 | 801 | 0 | 1.48 |

All three theories are fitted to data drawn with linear truth, so the BrokenLinear break and slopes are weakly identified and its sampling time reflects that misspecification; it is not representative. The BrokenLinear row did not converge under the project criteria (R-hat <= 1.01, bulk ESS >= 400): R-hat 1.026, ESS 197, 32 divergences. The mean `n_steps` column is absent for this run (the script prints it for future runs).

Compile is model build plus the first compile and call of logp-and-gradient. The logp+grad time is the mean of 200 calls at points jittered by 1e-3 about the initial point. Sample wall time includes model build and SNData validation inside `Sazerac`, nutpie's own compile, sampling and the log-likelihood and convergence computation. Peak RSS is the cumulative process maximum of one run over all theories, so rows 2 and 3 are not attributable to their theory (use `--theory` to run each separately). Posterior medians of M_B, Om0, x1_slope and c_slope matched truth to within about 0.01 (c_slope 2.992 vs 3.0) for the linear and quadratic runs.

Interpretation: sampling time is roughly the per-gradient cost times the number of gradient evaluations. Quadrature about doubles the gradient cost against the closed-form linear model. The broken-linear model is cheaper per gradient than quadrature yet took longer overall; this implies more gradient evaluations per draw (inferred from wall time divided by per-gradient time, not measured), plausibly from the poorly identified break under misspecification. The logp+grad timing uses PyTensor's compiled function, while nutpie uses its own backend, so the two are only indicative of each other.
