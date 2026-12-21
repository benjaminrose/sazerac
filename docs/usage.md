# Usage

Sazerac is pre-alpha. The usage guide and CLI reference arrive with the loaders, spec files and CLI (design build step 8).

## Performance

Each SN's likelihood is marginalized over its latent true values. Linear standardizations and one `BrokenLinear` are integrated in closed form and are fast. `Quadratic` and other nonlinear standardizations are integrated numerically per SN, which costs more.

Two `BrokenLinear` standardizations in one model (for example on both x1 and c) are comparatively slow. The second break is integrated numerically on both sides of the first, so one log-likelihood-and-gradient evaluation at 15,000 SNe takes about 1.35 s on an Apple M2 Pro. That is about 40 times a model with one `BrokenLinear` (33 ms) and about 55 times an all-linear one (25 ms). Sazerac emits a `sazerac.diagnostics.PerformanceWarning` when it builds such a model.

| Standardizations (x1, c) | logp + gradient, 15,000 SNe |
|---|---|
| Linear, Linear | 25 ms |
| BrokenLinear, Linear | 33 ms |
| Quadratic, Linear | 61 ms |
| BrokenLinear, BrokenLinear | 1.35 s |
