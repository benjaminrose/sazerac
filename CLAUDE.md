# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Sazerac is an early-stage Python package for Bayesian Type Ia supernova cosmology, built on PyMC (inference) and AstroPy (cosmology, tables). The package was previously called UNITY/SCOPE; those names still appear in docstrings, `__str__`/`__repr__`, the default model name (`"UNITY"`), `README.md` and the Sphinx stubs. The import name and main class are now `sazerac` / `Sazerac`.

`README.md` is an old design notebook (intended API, open questions, "v2 desires"), not user documentation. The approved design is `.claude/design/2026-12-19-sazerac-design.md`; its §10 build order is the roadmap, and each step's implementation plan lives in `.claude/plans/`.

## Commands

The environment is managed with uv (`uv.lock`, `.venv/`). Python >= 3.13.

```bash
uv sync --extra dev                                   # install with test deps
uv run pytest                                         # all tests (also: make test)
uv run pytest tests/test_sndata.py::test_data_from_pandas   # single test
uv run pytest --cov=src --cov-report term-missing     # coverage
uv run pytest -n 4                                    # parallel (pytest-xdist)
uv sync --extra docs && uv run sphinx-build -b html docs/ docs/_build
```

Tests use relative paths such as `tests/data/test_data.csv`, so run pytest from the repo root.

No ruff or mypy configuration exists yet in `pyproject.toml`.

## Architecture

Three input objects are combined by `Sazerac` into a single `pymc.Model`:

- `SNData` (`sndata.py`): normalizes a CSV path, dict, pandas DataFrame or AstroPy `Table` into an AstroPy `Table` at `.data`, and records which column names hold the magnitude (`m`, `m_err`), survey and Ia probability. Extra kwargs go to `Table.read`/`Table.from_pandas`.
- `SNTheory` (`sntheory.py`): three parallel lists, one entry per standardization variable: `variables` (data column names), `standardization` (`"linear" | "step" | "broken linear"`) and `populations` (`"normal" | "skewed normal"`). Allowed values live in the module-level `_standardizations` and `_obs_parent_populations` lists.
- `Cosmology` (`cosmology.py`): wraps an AstroPy cosmology instance plus `cosmo_vars`, the parameter names intended to be sampled. Subclasses (`FlatLambdaCDM`, `LambdaCDM`, `wCDM`, `w0waCDM`) forward kwargs to the AstroPy constructor.

`Sazerac._update_model()` (`sazerac.py`) builds the model and is re-run whenever the `sntheory` or `cosmology` property is set:

1. Global priors: absolute magnitude `M'_0` and intrinsic scatter `σ`.
2. For each SNTheory variable, `_add_population()` creates hyperpriors, a latent `<var>_true` per observation (dim `observation`), and an observed likelihood against the data column. It returns the latent variable.
3. `_add_standardization()` turns each latent variable into a correction term (`linear` uses a slope parameterized as `tan(θ)`).
4. Target = `cosmology.distmod(z)` + `M'_0` minus the corrections, then latent and observed magnitude nodes.

Current limitations that matter when editing:

- The cosmology is **not** sampled: `distmod` is evaluated once with the fixed AstroPy object and enters the graph as a constant. `cosmo_vars` is only used to size the `vars` coordinate.
- The data column `z` is hard-coded, and population likelihoods currently pass the value column as its own error (TODO in code).
- `step` and `broken linear` standardizations raise `NotImplementedError`. The CLI (`__main__.py`) has no `main` yet; `test_main.py` is `xfail`.
- `sample()` wraps `pymc.sample` and optionally extends the returned ArviZ `InferenceData` with prior and posterior predictive draws. Default draws are tiny (50/50, 1 chain) for testing.

## Known Breakage

`Sazerac` requires a magnitude column named by `SNData.m` (default `"m"`); test fixtures carry `m` and `m_err`. If the `m_err` column is missing, the model warns and uses a placeholder error of 0.1. `test_updating_sntheory` is a strict `xfail` until `"broken linear"` is implemented; remove the marker then.

## Docs

`docs/` uses Sphinx + MyST + Furo. `docs/usage.md` and `docs/reference.md` are unfilled cookiecutter templates (they reference `{{cookiecutter...}}` and a `scope` module). `.readthedocs.yml` still targets Python 3.8.
