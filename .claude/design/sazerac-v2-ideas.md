# Sazerac v2 ideas

Ideas carried over from the old README that the approved design does not cover.

- Cross-term standardization coefficients, for example an x1·c interaction term.
- Redshift PDFs instead of point redshifts (photometric-redshift SNe). This matters for Roman/LSST photometric-host samples and may need design discussion earlier than the others.
- A cosmology-free mode that only tests host and standardization correlations (Rose et al. 2021 style).
- Sampling with checkpoints, so a long run can be resumed.
- Model diagram output, for example `pm.model_to_graphviz`.
