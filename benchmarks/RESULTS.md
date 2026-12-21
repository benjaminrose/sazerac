# Single-population benchmark results

- Date: 2026-12-20
- Machine: Apple M2 Pro, 12 cores; macOS 27.2.1
- Software: Python 3.13.3, PyMC 6.3.1, PyTensor 3.3.8, nutpie 0.16.11
- Command: `uv run python benchmarks/single_population.py`
- Setup: 15,000 SNe (data seed 0, linear truth), `FlatLambdaCDM`, Normal populations for x1 and c with linear c, 32 quadrature nodes, `sample(draws=500, tune=500, chains=4)` with nutpie (seed 1)

| Theory (x1 / c) | Compile (s) | logp+grad (ms) | Sample wall (s) | Max R-hat | Min bulk ESS | Divergences | Peak RSS (GB) |
|---|---|---|---|---|---|---|---|
| Linear / Linear | 11.3 | 35.0 | 301.8 | 1.003 | 1028 | 0 | 1.20 |
| BrokenLinear (fitted break) / Linear | 9.6 | 45.0 | 754.8 | 1.026 | 197 | 32 | 1.24 |
| Quadratic (quadrature) / Linear | 11.2 | 70.8 | 676.5 | 1.007 | 801 | 0 | 1.48 |

Compile is model build plus the first compile and call of logp-and-gradient. The logp+grad time is the mean of 200 calls at points jittered by 1e-3 about the initial point. Sample wall time includes nutpie's own compile. Peak RSS is the cumulative process maximum, so it is monotone across rows. Posterior medians of M_B, Om0, x1_slope and c_slope matched truth to within about 0.01 (c_slope 2.992 vs 3.0) for the linear and quadratic runs.

Interpretation: sampling time is the per-gradient cost times the number of gradient evaluations (tree size). Quadrature roughly doubles the gradient cost against the closed-form linear model. The broken-linear model is cheaper per gradient than quadrature but took longer overall because the fitted break point makes the geometry harder, with more gradient evaluations, 32 divergences and a low ESS (197) at these chain lengths.
