# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Sazerac is an early-stage Python package for Bayesian Type Ia supernova cosmology, built on PyMC (inference) and AstroPy (cosmology, tables). The package was previously called UNITY/SCOPE; those names no longer appear in code or docs. The import name and main class are `sazerac` / `Sazerac`.

The approved design is `.claude/design/2026-12-19-sazerac-design.md`; its §10 build order is the roadmap, and each step's implementation plan lives in `.claude/plans/`. New future-work requests and deferred items go in GitHub issues (benjaminrose/sazerac), not in planning files.

## Commands

The environment is managed with uv (`uv.lock`, `.venv/`). Python >= 3.12.

```bash
uv sync --extra dev                                   # install with dev deps (pytest, ruff, mypy)
uv run pytest                                         # all tests (also: make test)
uv run pytest tests/test_sndata.py::test_data_from_pandas   # single test
uv run pytest -m "not slow"                           # skip sampling tests (marker: slow)
uv run pytest --cov=src --cov-report term-missing     # coverage
uv run pytest -n 4                                    # parallel (pytest-xdist)
uv run ruff format src tests scripts benchmarks && uv run ruff check src tests scripts benchmarks && uv run mypy
make spell                                            # codespell (config in pyproject.toml; pre-commit hook in .pre-commit-config.yaml)
make check                                            # codespell, format check, ruff, mypy, pytest, docs build
make check PYTEST_ARGS='-m "not slow"'                # same, without slow tests
make docs                                             # Sphinx build with warnings as errors
uv run python benchmarks/single_population.py [--quick]   # Roman-scale benchmark (15,000 SNe; --quick is a 1,000-SN smoke test); record full-run numbers in benchmarks/RESULTS.md
```

Tests use relative paths such as `tests/data/test_data.csv`, so run pytest from the repo root. `tests/synthetic.py` (imported as `from synthetic import ...`, since pytest puts `tests/` on `sys.path`) holds `TRUTH` and `make_single_population(n_sn, seed, truth=TRUTH, x1_shift=None)`, which draws a Tripp dataset (or one with x1 shifted by a given `Standardization`, params `x1_<param>` from `truth`) using AstroPy distances independent of the code under test. `tests/test_quadrature.py` imports `obs_logp` and `to_point` from `test_sazerac`. Ruff (E, F, I, B, UP; line length 88), mypy (python 3.12 floor, `src`) and pytest are configured in `pyproject.toml`.

## CI

`.github/workflows/ci.yml` runs on pull requests and pushes to `main`. Job `check` is a Python 3.12/3.13/3.14 matrix running `make check PYTEST_ARGS='-m "not slow"'`. Job `package` runs `uv build` and `scripts/smoke_test.py` against the wheel and the sdist. Actions are pinned by commit SHA. `.github/CODEOWNERS` assigns every file to the owner. `make check` also formats and lints `scripts/` and `benchmarks/`.

## Architecture

`sazerac/__init__.py` exports `SNData`, `SNTheory`, `SNPopulation`, `Sazerac`, `FlatLambdaCDM`, `Fixed` and the modules `priors`, `populations`, `standardizations` (`Normal` exists in both of the first two, so neither is top level). Three input objects are combined by `Sazerac` into a single `pymc.Model`:

- `SNData` (`sndata.py`): `SNData.from_table(data, observables, errors, covariances=None, redshift="z", survey=None)` takes a path, dict, DataFrame or AstroPy `Table` and builds `.values` (n_sn, k), per-SN `.covariance` (n_sn, k, k; diagonal from error columns plus optional pairwise covariance columns), `.z`, `.survey_labels` and `.table` (a copy of the input). Construction validates columns, NaNs, errors > 0, z > 0 and symmetric positive-definite covariances, raising `ValueError` that names the column or SN index. `SNData(table, observables, covariance)` takes a covariance array directly.
- `SNTheory` (`sntheory.py`): `magnitude`, `distributions` and `slopes` keyed by observable (`Population` and `Standardization` components), `absolute_magnitude` and `dispersion` priors, and optional `SNPopulation`s. Properties are shared by default; a population overrides only what it declares. `resolved()` maps population name to property key (`x1`, `x1_slope`) to `(component, is_own)`; with no populations there is one implicit population `"all"`. Every population must resolve every property. Spec dicts: `SNTheory.to_spec()` returns `{"magnitude", "distributions", "slopes", "absolute_magnitude", "dispersion", "populations": [{"name", "distributions", "slopes"}]}` (all keys always present; unknown or missing keys raise `ValueError`). `spec.model_to_spec` wraps it as `{"spec_version": SPEC_VERSION, "theory", "cosmology"}`.
- `Cosmology` (`cosmology.py`, a `Component` of kind `cosmology`): `E(z, **params)` and `distmod(z, **params)` build the distance modulus in the PyMC graph at a fixed reference H0 = 70 (`H0_REF`) by per-interval 8-node Gauss-Legendre integration of 1/E over the sorted unique redshifts. `FlatLambdaCDM` samples `Om0` (default `Uniform(0, 1)`); `Fixed(cosmology)` or `Fixed(astropy_class=..., **params)` wraps an AstroPy cosmology as graph constants. `Fixed.distmod` adds 5 log10(H0/H0_REF) to AstroPy's value so it is referenced to H0 = 70 like `FlatLambdaCDM`. `Fixed.settings()` is `{"astropy_class": <name>, **constructor params}` with JSON-safe values: floats, lists (`m_nu`, omitted when zero) or `None` (`Ob0`) (assumed form); its spec keys are dynamic via `Component.spec_settings_keys`. The base `Cosmology.distmod` assumes flatness (D_L = (1 + z) c/H0 times the integral of 1/E), so a curved subclass must override `distmod`, not only `E`. `distmod` raises `ValueError` for z <= 0 or non-finite z. `LambdaCDM`, `wCDM`, `w0waCDM` return in design step 7.

- `priors.py`: frozen, validated prior declarations (`Normal`, `HalfNormal`, `HalfCauchy`, `Uniform`, `TanAngle`) that build PyMC variables via `to_pymc(name, dims)` inside a `pm.Model`; `to_spec()`/`from_spec()` round-trip them as JSON-safe dicts. `TanAngle` makes `name_angle ~ Uniform` and a `tan` Deterministic.
- `components.py`: `Component` base class. A subclass declares `kind` (via abstract bases `Population`, `Standardization`, `Cosmology`), default `params` priors that instances override (`priors=`), and optional `settings()` (non-prior constructor arguments, listed in `settings_keys`). Concrete subclasses register under `(kind, name)` on class creation (name is the class name or `name=` keyword; `abstract=True` skips registration; a different class under an existing key raises `ValueError`). `to_spec()` writes `{"type", "priors", **settings}`; `components.from_spec(kind, spec)` rebuilds it, and a `type` like `"pkg.mod:Cls"` is an import path (used for user components outside `sazerac`).
- `populations.py`: `Population` (`form` gives a `GaussianForm`, `draw`) and `Normal`. `standardizations.py`: `Standardization` with `magnitude_shift` and `marginal_form`; `Linear` and `BrokenLinear` return a closed-form `LinearShift`/`BrokenLinearShift`, `Quadratic` returns `None` (the builder integrates it by quadrature). `kinks(**params)` lists true values where the shift is not smooth (default `()`, `BrokenLinear` gives its break). `magnitude_shift` uses only operators and `abs`, so it works on NumPy and PyTensor inputs.

`builder.build_model(data, theory, cosmology)` (`builder.py`), called by `Sazerac.__init__`; it first calls `check_observables` (missing observable raises `ValueError` listing the available ones):

1. Coords `"sn"` and `"observable"` = `(theory.magnitude, *theory.standardized_observables())`; data values and covariances are reordered to it and extra data observables dropped.
2. Parameters from `parameter_priors(theory, cosmology)`: `M_B`, `sigma_int`, cosmology params by name (`Om0`), then per observable `f"{obs}_{param}"` for population and standardization params (`x1_mu`, `x1_sigma`, `x1_slope`; `x1_slope_low`, `x1_slope_high`, `x1_break_point` unless the break is fixed). `TanAngle` priors also create `<name>_angle`. A name declared twice (for example a user population param `slope` next to `Linear()`) raises `ValueError` naming both components.
3. The reordered observation matrix is stored as `pm.Data("observations", dims=("sn", "observable"))` (in `constant_data` of the results). It is recorded for provenance only: the logp reads a NumPy copy, so `pm.set_data({"observations": ...})` does not change the likelihood. `"obs"` is a `pm.CustomDist` with dims `("sn",)`: its observed value is the magnitude column and the other observables enter its logp as constants, so the pointwise log-likelihood has one term per SN. The logp is `marginal_logp`, the closed-form marginal over the Gaussian latents (batched Cholesky): all-linear latents give one multivariate normal with covariance C_i + A diag(sigma^2) A^T + sigma_int^2 e0 e0^T; one broken-linear latent gives a log-sum-exp of two normal-times-log-normal-CDF terms (`pymc...dist_math.normal_lcdf`, stable in the tails, Sherman-Morrison for the rank-one update). Hybrid marginalization: latents whose `marginal_form()` is `None`, and broken-linear latents after the first, are integrated by Gauss-Hermite quadrature (`quadrature.gauss_hermite(n)`, nodes and log-weights against N(0, 1)). Per SN the nodes sit on the joint Gaussian conditional of the quadrature latents given all of the SN's observables (`_proposal`): each shift is linearized about the latent's prior-times-own-measurement mean (slope from `pytensor.grad`), other linear latents are marginalized, and a closed-form broken-linear latent uses its mean slope for this step only (for kink windows, `_proposal(side=...)` instead uses each side's exact slope and constant). Several latents use a tensor-product grid through the lower Cholesky factor L of the conditional covariance (u = mean + L x), built one latent at a time. A latent with kinks (`Latent.kinks`, from `Standardization.kinks`; the second `BrokenLinear`) is split there into pieces. For each piece `_proposal` is rerun with that latent's linearization point clipped into the piece (so it uses the piece's own slope), the piece's Gaussian is conditioned on the earlier latents' u, and the piece's window is clip(mean, piece) +- `_KINK_RANGE` (10) of its sd, intersected with the piece; each window gets `n_quadrature` Gauss-Legendre nodes (an empty window gets weight 1e-300, so a far-tail kink is stable and differentiable). Per-piece windows are needed because with strongly different slopes the target is much wider than, or shifted from, the single linearized proposal (a fixed +-10 proposal-sigma window left errors up to 5e-4). Smooth latents use Gauss-Hermite. Gauss-Legendre on a finite window was chosen over a CDF-variable map because the target-to-proposal ratio can grow in the tails, which makes the CDF-mapped integrand singular at the ends.

To add a nonlinear standardization: subclass `Standardization`, declare `params`, implement `magnitude_shift(true_value, **params)` with PyTensor-compatible operators; it must be elementwise in `true_value` (evaluated on (n_sn, n_nodes) tensors, and the proposal takes its slope as `grad(sum(shift), u)`, which is per-SN only for an elementwise shift) and return `None` from `marginal_form`; the builder integrates it numerically. If the shift has kinks (points where it is continuous but not smooth), override `kinks(**params)` to return their true-value locations as a tuple (default `()`; `BrokenLinear` returns `(break_point,)`), since quadrature splits at them.

`Sazerac.sample()` runs `pm.sample` (default `nuts_sampler="nutpie"`), always stores the pointwise log-likelihood, writes `json.dumps(model_to_spec(...))` to `idata.attrs["sazerac_spec"]`, and warns (`diagnostics.ConvergenceWarning`) when `diagnostics.check_convergence` (max rank R-hat <= 1.01, min bulk ESS >= 400, no divergences) fails. A NaN R-hat or ESS fails the check unless that variable's draws are exactly constant; missing `sample_stats["diverging"]` raises `ValueError`. `summary()` adds parameter priors and cosmology to `SNTheory.summary()`.

Current limitations that matter when editing:

- Single population only: `SNTheory` accepts `SNPopulation`s, but the builder (`_components`) raises `NotImplementedError` when `theory.populations` is non-empty (design build step 4). Populations must return `GaussianForm`.
- Quadrature cost grows as the product of per-latent node counts per SN: `n_quadrature` for a smooth latent, `n_quadrature * (kinks + 1)` for one with kinks, times 3 when a closed-form broken-linear latent is also present (32 nodes: 1024 for two smooth latents; 192 for a second `BrokenLinear`). Two `BrokenLinear` standardizations are therefore slow: logp+grad at 15,000 SNe on an M2 Pro is about 1.35 s, against 33 ms for one `BrokenLinear` and 25 ms all-linear (`benchmarks/two_broken_timing.py`). The reason: the closed-form x1 break makes the c target a mixture over the two x1 sides, so every c piece gets a window per x1 side, and the union is covered by three Gauss-Legendre segments (one wide union window lost resolution, 2.6e-1 error at 32 nodes). `build_model` warns with `diagnostics.PerformanceWarning` in this configuration (a kinked quadrature latent beside a closed-form break). Bimodal integrands converge slowly: Quadratic x1 with curvature 0.1 and x1 error 2.0 needs about 48 nodes for 1e-6 (3.9e-5 at 32). A smooth quadrature latent placed after a kinked one is still centred on the global proposal (untested).
- `"obs"` has no `random`, so prior and posterior predictive sampling are not available yet. `build_model`'s `name` is a label only (a PyMC model name would prefix every variable).
- The CLI (`__main__.py`) has no `main` yet; `test_main.py` is `xfail` until design build step 8.

## Known Breakage

`pyproject.toml` sets a floor `pytensor>=3.3.4` (locked at 3.3.8): PyTensor 3.3.0 to 3.3.3 pass `-ld64` to Apple clang 21, which rejects it, so C compilation (and `model.initial_point()`, `pm.sample`) crashes on macOS.

## Docs

`docs/` uses Sphinx + MyST + Furo. `docs/reference.md` holds one `automodule` block per public module; add new modules there. `docs/usage.md` is a placeholder until the CLI exists. Read the Docs builds on Python 3.13 via uv (`.readthedocs.yml`, `docs` extra) and publishes to https://sazerac.readthedocs.io, with a preview build on each pull request. `make docs` builds with `-W`, so any warning fails.

## Packaging

The version is single-sourced in `pyproject.toml`; `sazerac.__version__` reads it from installed metadata, so on a release also update `version` and `date-released` in `CITATION.cff`. Every PR adds a line under `## [Unreleased]` in `CHANGELOG.md` (Keep a Changelog). `src/sazerac/py.typed` marks the package as typed. Optional GPU sampling lives in the `jax` extra.
