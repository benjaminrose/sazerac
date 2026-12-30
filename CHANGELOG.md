# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `PolynomialContaminants` (`SNTheory(contaminants=)`): misclassified transients in a photometric sample, weighted by each supernova's type probability with a fitted `contaminant_scale`. Their mean offset and scatter are quadratic in redshift. `SNData(type_probability=)` names the column; spectroscopic data leaves the component out. `Sazerac` warns when type probabilities are not used, or contaminants have none (usage guide, "Spectroscopic and photometric samples").
- `contaminants.Contaminants` and `ContaminantTerm`: the interface for another contaminant model, a sum of Gaussians that can depend on redshift; `contaminants.contaminant_weight` and `builder.contaminant_dims`.
- `Outliers` (`sazerac.contaminants`): a broad component for objects that no population describes, with a fitted `outlier_fraction` (prior mean 1%) and fitted widths in magnitude, x1 and c. `Outliers(widths=, priors=)` changes its priors and `outliers=False` removes it (usage guide, "Outliers").
- `priors.Beta`, `Component.parse_settings`, and `benchmarks/single_population.py --theory linear_outliers`.
- Several SN Ia populations in one model: each SN's likelihood is summed over the populations, weighted by their `fraction` (`SNTheory(fractions=)`, default `priors.Dirichlet(1.0)`). `order_by="x1"` keeps populations of the same form apart by the order of their means; `identified_by_priors=True` leaves that to your priors; building fails if neither is given (usage guide, "Keeping populations apart"). `SNPopulation(magnitude_offset=)` lets a population differ in absolute magnitude.
- `populations.GaussianMixtureForm`: a population's distribution can be a sum of Gaussians, with nothing sampled per supernova; the cost grows as the product of the term counts (usage guide, "A population that is not one Gaussian").
- `priors.TruncatedNormal`, `priors.Dirichlet` and `priors.ordered_normal`; `builder.component_logps`, `component_names` and `ordered_means`; `Population.location`, which names the mean parameter.
- The model graph boxes each population's own parameters, and the fractions with the ordered means; `graph_layout` also places array nodes that have a group.
- `benchmarks/single_population.py --theory two_populations`.
- `FlatwCDM` (samples `Om0`, `w0`), `Flatw0waCDM` (`Om0`, `w0`, `wa`) and curved `LambdaCDM` (`Om0`, `Ok0`), with default `w0`, `wa` and `Ok0` priors that follow DES-SN5YR. A cosmology that is impossible for the data (no Big Bang, or a supernova at or beyond the antipode) has zero likelihood.
- Usage guide and README examples fit all five cosmologies, and slow tests recover the true parameters with each new one.
- `Sazerac.replace()` and `SNTheory.replace()` build a variant with only the named parts changed; the original is unchanged.
- `obs` can be drawn from (`pm.draw`, prior and posterior predictive sampling) as the marginal of m_B, and `observations` is an input of `obs`, so PyMC can build the model graph. Do not pair the draws with the observed x1 or c. `pm.set_data({"observations": ...})` now changes x1 and c in the likelihood (before, it had no effect) but not m_B or the covariances; to change data, build a new `Sazerac`.
- Design revision 5 and plan 4: several SN Ia populations, with outliers and photometric contaminants as two separate components.
- Design revision 4 and plan 3: `replace()` for variants, and flat wCDM, flat w0waCDM and curved ΛCDM ahead of mixtures.
- `Sazerac.graph()` (`sazerac.graph`): a `graphviz.Digraph` of the sampled model with parameters boxed by role (`builder.parameter_groups`). `graphviz>=0.21` is now a dependency; rendering also needs the Graphviz `dot` program.
- `Sazerac.save_graph()` and `sazerac.graph.save_graph()`: write the model graph as `.dot`, `.gv`, `.svg`, `.pdf` or `.png` (`GRAPH_FORMATS`); CI installs Graphviz, and the usage guide has a "Checking the model graph" section.
- Tooling: ruff, mypy and pytest configuration, `make check`, and API docs.
- README rewritten as user-facing documentation.
- Packaging metadata (license, classifiers, URLs, `py.typed`, `jax` extra), `CITATION.cff` and this changelog.
- GitHub Actions CI: `make check` on Python 3.12 to 3.14, wheel and sdist smoke tests, and CODEOWNERS.
- `sazerac.priors`: declarative prior classes (`Normal`, `HalfNormal`, `HalfCauchy`, `Uniform`, `TanAngle`) with spec round-trip.
- Spelling checks with codespell in `make check`, CI and a pre-commit hook; contributor guide rewritten for the current tooling.
- Read the Docs badge and documentation link in the README.
- `sazerac.components`, `sazerac.populations`, `sazerac.standardizations`: component interfaces, name registry with import-path user components, `Normal` population, and `Linear`, `BrokenLinear` and `Quadratic` standardizations.
- `sazerac.cosmology`: sampled `FlatLambdaCDM` (in-graph distance modulus, Gauss-Legendre integral) and `Fixed` AstroPy cosmology.
- `sazerac.SNData`: core form with observables, per-SN covariance (diagonal, pairwise or full) and validation.
- `sazerac.SNTheory` and `SNPopulation`: per-observable distributions and slopes with shared-by-default populations, `summary()`, and `sazerac.spec` (`model_to_spec`, `model_from_spec`, `SPEC_VERSION`).
- `sazerac.Sazerac`, `sazerac.builder` and `sazerac.diagnostics`: single-population model with closed-form per-SN marginal likelihood (linear and one broken-linear standardization), nutpie sampling with pointwise log-likelihood and embedded spec, and convergence checks. Requires `pytensor>=3.3.4` (older releases fail to compile with Apple clang 21).
- `sazerac.quadrature` and Gauss-Hermite marginalization in `sazerac.builder`: standardizations without a closed form (`Quadratic`, user-defined) and extra broken-linear latents are integrated per SN on a tensor-product grid (`build_model(n_quadrature=...)`, default 32 nodes per latent). `Standardization.kinks()` lists non-smooth points, and quadrature splits there (Gauss-Legendre on a window sized from each piece's own conditional), so a second `BrokenLinear` matches the scipy reference to 1e-6, including strongly different slopes on either latent. Two broken-linear standardizations are comparatively slow (about 40x one); `build_model` warns with the new `diagnostics.PerformanceWarning`.
- `benchmarks/single_population.py`: Roman-scale (15,000 SN) benchmark of compile time, logp+gradient time and nutpie sampling for linear, broken-linear (on linear and on broken-linear truth) and quadratic standardizations; results in `benchmarks/RESULTS.md`.
- Model building rejects parameter names declared by two components (for example a population param `slope` next to `Linear()`).
- `summary()` lists every population and standardization component with its class and fixed settings, for example a fixed `BrokenLinear` break point.
- README and usage guide examples of the standard analysis: several cosmologies fitted to the same data and SN theory.

### Changed

- The default model now includes outliers, so results change and take longer to sample. Use `SNTheory(outliers=False)` or `replace(outliers=False)` for the previous model. A theory with an observable other than x1 and c needs a width for it. Theory specs have the new key `outliers`, the component or `false`.
- `builder.parameter_priors`, `parameter_groups` and `component_names` take the data as well, and `component_logps` the redshifts and type probabilities. Theory specs have the new key `contaminants`, the component or `false`.
- Population names must be valid Python identifiers and not `outlier` or `contaminant`. Theory specs have the new keys `fractions`, `order_by` and `identified_by_priors`, and population specs `magnitude_offset`.
- `Sazerac` inputs (`data`, `theory`, `cosmology`, `name`) and `model` are read-only. Reassigning one used to leave the model unchanged while `summary()` and the spec saved with results described the new input; build a new `Sazerac` instead (usage guide, "Building a variant of an analysis").
- Minimum Python is 3.12; PyMC is 6.0 or newer and ArviZ 1.1 or newer.
- `uv.lock` updates: astropy 8.0.3, scipy 1.18.1, click 8.5.1, pytest 9.2.0, pytest-xdist 3.9.0.
- `SNData`, `SNTheory` and `Sazerac` are rewritten: the old column-name `SNData` wrapper, list-based `SNTheory` and model combiner are replaced by the forms above.
- Dependabot opens one pull request per week for all `uv.lock` and GitHub Actions updates instead of one per package.
- CI runs the tests on 4 workers (`pytest -n 4`).

### Fixed

- Drawing `obs` with a component class defined inside a function, or declared with `name=`, no longer fails under numba with "already registered". Unpickling a component no longer changes the registry; it used to replace a script's own class with an empty copy.
- `make check` lints `benchmarks/` again, and the README again says population mixtures are planned (both were lost in a merge).

### Removed

- The old `LambdaCDM`, `wCDM` and `w0waCDM` cosmology wrappers, replaced by the sampled `LambdaCDM`, `FlatwCDM` and `Flatw0waCDM`.
