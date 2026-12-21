# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Sazerac is an early-stage Python package for Bayesian Type Ia supernova cosmology, built on PyMC (inference) and AstroPy (cosmology, tables). The package was previously called UNITY/SCOPE; those names still appear in docstrings, `__str__`/`__repr__`, the default model name (`"UNITY"`). The import name and main class are now `sazerac` / `Sazerac`.

The approved design is `.claude/design/2026-12-19-sazerac-design.md`; its §10 build order is the roadmap, and each step's implementation plan lives in `.claude/plans/`.

## Commands

The environment is managed with uv (`uv.lock`, `.venv/`). Python >= 3.12.

```bash
uv sync --extra dev                                   # install with dev deps (pytest, ruff, mypy)
uv run pytest                                         # all tests (also: make test)
uv run pytest tests/test_sndata.py::test_data_from_pandas   # single test
uv run pytest -m "not slow"                           # skip sampling tests (marker: slow)
uv run pytest --cov=src --cov-report term-missing     # coverage
uv run pytest -n 4                                    # parallel (pytest-xdist)
uv run ruff format src tests && uv run ruff check src tests && uv run mypy
make check                                            # format check, ruff, mypy, pytest, docs build
make check PYTEST_ARGS='-m "not slow"'                # same, without slow tests
make docs                                             # Sphinx build with warnings as errors
```

Tests use relative paths such as `tests/data/test_data.csv`, so run pytest from the repo root. Ruff (E, F, I, B, UP; line length 88), mypy (python 3.12 floor, `src`) and pytest are configured in `pyproject.toml`.

## CI

`.github/workflows/ci.yml` runs on pull requests and pushes to `main`. Job `check` is a Python 3.12/3.13/3.14 matrix running `make check PYTEST_ARGS='-m "not slow"'`. Job `package` runs `uv build` and `scripts/smoke_test.py` against the wheel and the sdist. Actions are pinned by commit SHA. `.github/CODEOWNERS` assigns every file to the owner. `make check` also lints `scripts/`.

## Architecture

Three input objects are combined by `Sazerac` into a single `pymc.Model`:

- `SNData` (`sndata.py`): normalizes a CSV path, dict, pandas DataFrame or AstroPy `Table` into an AstroPy `Table` at `.data`, and records which column names hold the magnitude (`m`, `m_err`), survey and Ia probability. Extra kwargs go to `Table.read`/`Table.from_pandas`.
- `SNTheory` (`sntheory.py`): three parallel lists, one entry per standardization variable: `variables` (data column names), `standardization` (`"linear" | "step" | "broken linear"`) and `populations` (`"normal" | "skewed normal"`). Allowed values live in the module-level `_standardizations` and `_obs_parent_populations` lists.
- `Cosmology` (`cosmology.py`, a `Component` of kind `cosmology`): `E(z, **params)` and `distmod(z, **params)` build the distance modulus in the PyMC graph at a fixed reference H0 = 70 (`H0_REF`) by per-interval 8-node Gauss-Legendre integration of 1/E over the sorted unique redshifts. `FlatLambdaCDM` samples `Om0` (default `Uniform(0, 1)`); `Fixed(cosmology)` or `Fixed(astropy_class=..., **params)` wraps an AstroPy cosmology as graph constants. `Fixed.distmod` adds 5 log10(H0/H0_REF) to AstroPy's value so it is referenced to H0 = 70 like `FlatLambdaCDM`. `Fixed.settings()` is `{"astropy_class": <name>, **constructor params as plain floats}` (assumed form); its spec keys are dynamic via `Component.spec_settings_keys`. `distmod` raises `ValueError` for z <= 0 or non-finite z. `LambdaCDM`, `wCDM`, `w0waCDM` return in design step 7.

- `priors.py`: frozen, validated prior declarations (`Normal`, `HalfNormal`, `HalfCauchy`, `Uniform`, `TanAngle`) that build PyMC variables via `to_pymc(name, dims)` inside a `pm.Model`; `to_spec()`/`from_spec()` round-trip them as JSON-safe dicts. `TanAngle` makes `name_angle ~ Uniform` and a `tan` Deterministic. Not yet used by the combiner.
- `components.py`: `Component` base class. A subclass declares `kind` (via abstract bases `Population`, `Standardization`), default `params` priors that instances override (`priors=`), and optional `settings()` (non-prior constructor arguments, listed in `settings_keys`). Concrete subclasses register under `(kind, name)` on class creation (name is the class name or `name=` keyword; `abstract=True` skips registration; a different class under an existing key raises `ValueError`). `to_spec()` writes `{"type", "priors", **settings}`; `components.from_spec(kind, spec)` rebuilds it, and a `type` like `"pkg.mod:Cls"` is an import path (used for user components outside `sazerac`).
- `populations.py`: `Population` (`form` gives a `GaussianForm`, `draw`) and `Normal`. `standardizations.py`: `Standardization` with `magnitude_shift` and `marginal_form`; `Linear` and `BrokenLinear` return a closed-form `LinearShift`/`BrokenLinearShift`, `Quadratic` returns `None` (builder must integrate numerically). `magnitude_shift` uses only operators and `abs`, so it works on NumPy and PyTensor inputs. Not yet used by the combiner.

`Sazerac._update_model()` (`sazerac.py`) builds the model and is re-run whenever the `sntheory` or `cosmology` property is set:

1. Global priors: absolute magnitude `M'_0` and intrinsic scatter `σ`.
2. For each SNTheory variable, `_add_population()` creates hyperpriors, a latent `<var>_true` per observation (dim `observation`), and an observed likelihood against the data column. It returns the latent variable.
3. `_add_standardization()` turns each latent variable into a correction term (`linear` uses a slope parameterized as `tan(θ)`).
4. Target = `cosmology.distmod(z)` + `M'_0` minus the corrections, then latent and observed magnitude nodes.

Current limitations that matter when editing:

- The data column `z` is hard-coded, and population likelihoods currently pass the value column as its own error (TODO in code).
- `step` and `broken linear` standardizations raise `NotImplementedError`. The CLI (`__main__.py`) has no `main` yet; `test_main.py` is `xfail`.
- `sample()` wraps `pymc.sample` and optionally extends the returned ArviZ `InferenceData` with prior and posterior predictive draws. Default draws are tiny (50/50, 1 chain) for testing.

## Known Breakage

Old-combiner window (Tasks 4 to 7a): the old `Sazerac` (`sazerac.py`) still uses the removed cosmology API, so `tests/test_sazerac.py` is non-strict `xfail` at module level and `src/sazerac/sazerac.py` is excluded from mypy. Task 7a removes both.

`Sazerac` requires a magnitude column named by `SNData.m` (default `"m"`); test fixtures carry `m` and `m_err`. If the `m_err` column is missing, the model warns and uses a placeholder error of 0.1. `test_updating_sntheory`'s own strict `xfail` was dropped in Task 4 because it conflicts with the module-level marker (it failed with `TypeError`, not `NotImplementedError`).

## Docs

`docs/` uses Sphinx + MyST + Furo. `docs/reference.md` holds one `automodule` block per public module; add new modules there. `docs/usage.md` is a placeholder until the CLI exists. Read the Docs builds on Python 3.13 via uv (`.readthedocs.yml`, `docs` extra) and publishes to https://sazerac.readthedocs.io, with a preview build on each pull request. `make docs` builds with `-W`, so any warning fails.

## Packaging

The version is single-sourced in `pyproject.toml`; `sazerac.__version__` reads it from installed metadata, so on a release also update `version` and `date-released` in `CITATION.cff`. Every PR adds a line under `## [Unreleased]` in `CHANGELOG.md` (Keep a Changelog). `src/sazerac/py.typed` marks the package as typed. Optional GPU sampling lives in the `jax` extra.
