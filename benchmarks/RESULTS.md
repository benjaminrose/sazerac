# Benchmark results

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

### BrokenLinear on broken-linear truth

Data drawn with a real x1 break (`--theory broken_linear_truth`, own process so peak RSS is attributable), fitted with the same BrokenLinear (fitted break) / Linear theory. Truth: slope_low -0.20, slope_high -0.05, break_point 0.0 (the x1 mean), other values as `TRUTH`. Same data seed, sampler settings and sampling seed.

| Compile (s) | logp+grad (ms) | Sample wall (s) | Max R-hat | Min bulk ESS | Divergences | Mean n_steps | Mean depth | Peak RSS (GB) |
|---|---|---|---|---|---|---|---|---|
| 7.5 | 32.6 | 397.9 | 1.008 | 611 | 0 | 9.5 | 3.1 | 1.09 |

Medians: slope_low -0.198, slope_high -0.050, break_point 0.013 (truth 0.0); M_B -19.299, Om0 0.300. It passes `check_convergence` (R-hat <= 1.01, bulk ESS >= 400, no divergences). With an identified break the fit is about 1.9x faster than the linear-truth BrokenLinear row above (755 s, not converged), consistent with that row's cost coming from the unidentified break rather than from the model itself. This is one seed, so treat the ratio as indicative.

Compile is model build plus the first compile and call of logp-and-gradient. The logp+grad time is the mean of 200 calls at points jittered by 1e-3 about the initial point. Sample wall time includes model build and SNData validation inside `Sazerac`, nutpie's own compile, sampling and the log-likelihood and convergence computation. Peak RSS is the cumulative process maximum of one run over all theories, so rows 2 and 3 are not attributable to their theory (use `--theory` to run each separately). Posterior medians of M_B, Om0, x1_slope and c_slope matched truth to within about 0.01 (c_slope 2.992 vs 3.0) for the linear and quadratic runs.

Interpretation: sampling time is roughly the per-gradient cost times the number of gradient evaluations. Quadrature about doubles the gradient cost against the closed-form linear model. The broken-linear model is cheaper per gradient than quadrature yet took longer overall; this implies more gradient evaluations per draw (inferred from wall time divided by per-gradient time, not measured), plausibly from the poorly identified break under misspecification. The logp+grad timing uses PyTensor's compiled function, while nutpie uses its own backend, so the two are only indicative of each other.

### Two populations

- Date: 2026-12-22, same machine
- Software: Python 3.14.10 (free-threaded build), PyMC 6.5.0, PyTensor 3.4.1, nutpie 0.16.11
- Commands: `uv run python benchmarks/single_population.py --theory two_populations`, then the same with `--theory linear`

15,000 SNe drawn from two populations that differ in x1 (`TWO_TRUTH`: means -1.2 and 0.5, widths 0.6, 40% fast), fitted with `order_by="x1"` and shared linear slopes. The one-population row was rerun on the same day because the software differs from the runs above. Each row is one dataset and one run, in its own process.

| Theory | Compile (s) | logp+grad (ms) | Sample wall (s) | Max R-hat | Min bulk ESS | Divergences | Mean n_steps | Mean depth | Peak RSS (GB) |
|---|---|---|---|---|---|---|---|---|---|
| Two populations, Linear / Linear | 7.4 | 40.3 | 546.7 | 1.010 | 509 | 0 | 9.3 | 3.0 | 1.16 |
| One population, Linear / Linear | 9.3 | 20.6 | 186.6 | 1.006 | 1008 | 0 | 6.8 | 2.8 | 1.12 |

Medians: x1_mu_fast -1.212, x1_mu_slow 0.485, fraction_fast 0.389, x1_slope -0.148, c_slope 3.013, M_B -19.296, Om0 0.303. The fit passes `check_convergence`, but only just (R-hat 1.0098 against a limit of 1.01), so use more than 500 draws for a real analysis. A second population doubles the cost of one gradient, as expected from one marginal likelihood per population, and sampling takes 2.9 times as long because each draw also needs more steps.

### One population with outliers (the default model)

- Date: 2026-12-29, same machine
- Software: Python 3.14.10 (free-threaded build), PyMC 6.5.1, PyTensor 3.4.1, nutpie 0.16.11
- Commands: `uv run python benchmarks/single_population.py --theory linear_outliers`, then the same with `--theory linear`

All results above are for models without outliers. An `SNTheory` now includes them by default, so the first row is what a default one-population theory costs. Its data are the linear-truth data with 1% of the 15,000 SNe replaced by outliers, half 1 to 2 mag too faint and half too bright (`add_outliers`). The second row was rerun on the same day, on the data without outliers. Each row is one dataset and one run, in its own process.

| Theory | Compile (s) | logp+grad (ms) | Sample wall (s) | Max R-hat | Min bulk ESS | Divergences | Mean n_steps | Mean depth | Peak RSS (GB) |
|---|---|---|---|---|---|---|---|---|---|
| One population with outliers, Linear / Linear | 10.1 | 56.1 | 511.6 | 1.007 | 1000 | 0 | 6.9 | 2.9 | 1.16 |
| One population, Linear / Linear | 7.6 | 28.3 | 249.5 | 1.006 | 1008 | 0 | 6.8 | 2.8 | 0.98 |

Medians with outliers: outlier_fraction 0.011 (truth 0.01), sigma_int 0.099, x1_slope -0.150, c_slope 2.993, M_B -19.301, Om0 0.300. Both fits pass `check_convergence`. The outlier component doubles the cost of one gradient, because it is a second marginal likelihood per SN, and sampling takes 2.1 times as long with the same number of steps per draw. The one-population row is slower than on 2026-12-22 (20.6 ms and 186.6 s) for reasons not investigated; background programs were running, so compare rows of the same day.
