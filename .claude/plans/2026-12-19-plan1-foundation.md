# Plan 1: Tooling and Single-Population Foundation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Clean tooling and packaging, then an end-to-end Sazerac model with one SN population, marginalized latents (closed form for linear and broken-linear standardizations, quadrature for quadratic), a sampled flat ΛCDM cosmology and a spec round-trip, run with nutpie.

**Architecture:** Declarations (`SNData`, `SNTheory`, `Cosmology`, components with declared priors) are plain Python objects. `builder.build_model` compiles them into a PyMC model whose per-SN likelihood is marginal over latent true values: closed form where the standardization allows it, Gauss–Hermite quadrature otherwise. Every component has a registered name and serializes to a spec dict. `Sazerac` validates the three declarations together, builds, samples and runs convergence diagnostics.

**Tech Stack:** Python ≥ 3.12, uv, PyMC 6.x (locked 6.3.1), PyTensor, nutpie, ArviZ 1.x (locked 1.3), AstroPy, pytest, ruff, mypy.

**Spec:** `.claude/design/2026-12-19-sazerac-design.md` (approved 2026-12-19; revision 2 approved 2026-12-20). This plan implements design build-order steps 1 to 3. Spec round-trip here is the dict form for priors, components, theory and cosmology; YAML files, data sections, `Sazerac.from_spec()` and the CLI come in design step 8. Later plans follow design §10 steps 4 to 11 (mixtures and contaminants through Bayes factors), with DES-SN5YR acceptance at step 8.

## Global Constraints

- Python ≥ 3.12 (set `requires-python = ">=3.12"` in Task 1c; no 3.13-only features); environment managed with uv; run tools via `uv run`.
- PyMC ≥ 6.0 (locked 6.3.1), the first release built on ArviZ 1.x (`arviz>=1.1`); results are ArviZ 1.x `xarray.DataTree` objects as returned by `pm.sample`.
- All model math is differentiable PyTensor. The model is fully continuous (no discrete latent variables).
- Default sampler is `nuts_sampler="nutpie"`.
- Inputs are pre-standardization only; no silent placeholder uncertainties.
- Type hints define interfaces; docstrings are 1 to 2 sentences, no argument listings.
- `uv run pytest`, `uv run ruff check`, `uv run ruff format --check`, `uv run mypy src` all pass before a task is done; show the output.
- Git: never commit to `main` except the initial commit (Task 0, confirmed by the user). One branch and one PR per task; the owner merges. No `Co-authored-by` or assistant attribution in commits or PRs. Stage explicit paths. Never bypass hooks.
- Stacked PRs: Tasks 2 to 8 (including 7a and 7b) are built together, so each task branches from the previous task's branch and opens its PR with that branch as base (GitHub retargets it to `main` when the base merges). A broken `main` between merges is accepted (user, 2026-12-20).
- Every task commit also updates the `CLAUDE.md` sections that the task makes stale, in the same commit. From Task 1c on, every PR also adds a line under `## [Unreleased]` in `CHANGELOG.md`. Progress is tracked by this plan's checkboxes.
- Old-combiner window: Task 4 starts replacing the modules the old `Sazerac` uses. Task 4 marks `tests/test_sazerac.py` with a module-level `pytestmark = pytest.mark.xfail(reason="old combiner; replaced in Task 7a", strict=False)` and adds `src/sazerac/sazerac.py` to mypy `exclude`; Task 7a removes both. `make check` stays green for every task.
- Distance moduli use a fixed reference H0 = 70 km/s/Mpc; H0 is degenerate with M_B without a distance ladder (design non-goal).

## Review Focus

1. A theory references an observable the data does not have (typo such as `"X1"`). Expect `ValueError` at `Sazerac(...)` naming the missing observable and listing available ones. Test in Task 7a.
2. An error column has a NaN, zero or negative value, or a supplied covariance matrix is not positive-definite. Expect `ValueError` naming the column (or SN index). Test in Task 5.
3. A broken-linear break far outside the data (one piece nearly empty for every SN). Expect a finite log-probability and gradient (stable log normal CDF), equal to the linear model's within 1e-8 when the break is 10σ away. Test in Task 7a.
4. A quadratic standardization when the latent's conditional width is very small (precise x1) or very large (noisy x1). Expect quadrature to match the high-order reference within tolerance in both regimes. Test in Task 7b.
5. A spec with an unknown key, an unknown component or prior name, a bad import path, or a wrong `spec_version`, or two components registered under one name. Expect `ValueError` naming the offending key, name, path or version. Test in Tasks 3 and 6.

---

### Task 0: Initial commit

**Files:**
- Modify: `.gitignore`
- Create: `scratch/.gitkeep` (directory is ignored except this file)

- [ ] **Step 1:** Append to `.gitignore`: `.DS_Store`, `.coverage`, `.pytest_cache/`, `docs/_build/`, `scratch/*`, `!scratch/.gitkeep`.
- [ ] **Step 2:** Run `git status --short` and confirm no `.DS_Store`, `.coverage` or `docs/_build` paths are listed.
- [ ] **Step 3:** **Ask the user to confirm** the initial commit goes directly to `main` (new-repository exception), then stage explicit paths (`.gitignore .readthedocs.yml CLAUDE.md CODE_OF_CONDUCT.md CONTRIBUTING.md LICENSE README.md docs makefile pyproject.toml src tests uv.lock scratch/.gitkeep .claude`) and commit `chore: initial import of existing Sazerac code`. `todo.md` is not committed (retired into design §10); the user deletes it.
- [ ] **Step 4:** Create the public repository and push `main`: `gh repo create benjaminrose/sazerac --public --source . --remote origin --description "Bayesian Type Ia supernova cosmology with PyMC" --push`. Confirm `git remote -v` shows `origin`.

### Task 1: Tooling

Branch: `tooling`.

**Files:**
- Modify: `pyproject.toml`, `makefile`, `src/sazerac/*.py` (lint and type fixes only), `tests/test_sazerac.py`, `CLAUDE.md`
- Modify: `docs/conf.py`, `docs/index.md`, `docs/reference.md`, `docs/usage.md`, `.readthedocs.yml`
- Delete: `tests/__initi__.py` (tests do not need a package marker), `docs/requirements.txt` (RTD installs the `docs` extra with uv)

- [ ] **Step 1:** `uv add --optional dev ruff mypy`; `uv add pandas nutpie`. Confirm `uv.lock` updates.
- [ ] **Step 2:** Add to `pyproject.toml`:
  - `[tool.ruff]` `line-length = 88`, `target-version = "py312"`; `[tool.ruff.lint] select = ["E", "F", "I", "B", "UP"]` (pydocstyle not enabled: the docstring rule is 1 to 2 sentences, which `D` rules would fight).
  - `[tool.mypy]` `python_version = "3.12"` (the floor, so 3.13-only features are caught), `files = ["src"]`, `ignore_missing_imports = true`.
  - `[tool.pytest.ini_options]` `testpaths = ["tests"]`, `markers = ["slow: sampling tests (deselect with -m 'not slow')"]`.
- [ ] **Step 3:** API reference docs, generated from docstrings and type hints:
  - `docs/conf.py`: keep `autodoc`, `napoleon`, `sphinx_click`, `myst_parser`, `autodoc_typehints = "description"`.
  - `docs/reference.md`: one `automodule` block (`:members:`) per public module (`sazerac.sazerac`, `sazerac.sndata`, `sazerac.sntheory`, `sazerac.cosmology` today; each later task adds its new modules here).
  - `docs/usage.md`: two sentences saying Sazerac is pre-alpha and the usage guide and CLI reference arrive with the loaders, spec files and CLI (design build step 8). Remove the cookiecutter `click` directive, which points at a `main` that does not exist yet.
  - `docs/index.md`: point the changelog link at `https://github.com/benjaminrose/sazerac/releases`; keep the command-line reference link to `usage`.
  - `.readthedocs.yml`: `build.os: ubuntu-26.04`, `build.tools.python: "3.13"`, `python.install: [{method: uv, command: sync, extras: [docs]}]`, keep `sphinx.configuration`, drop `python.version`.
- [ ] **Step 4:** Add makefile targets: `docs` runs `uv run --extra docs sphinx-build -W -b html docs docs/_build`; `check` runs `uv run ruff format --check src tests`, `uv run ruff check src tests`, `uv run mypy`, `uv run pytest`, then `make docs`. List both in `help`.
- [ ] **Step 5:** Run `make check`; fix every finding in existing code and docs (unused imports and locals, mutable defaults in `sample()`, `str | None` for `survey`/`pIa`, `__eq__` signature, import sorting, Sphinx warnings). Do not change behavior.
- [ ] **Step 6:** Run `make check`. Expected: all five pass; pytest `20 passed, 3 xfailed`; Sphinx builds with no warnings.
- [ ] **Step 7:** Update `CLAUDE.md`: Commands (ruff, mypy, `make check`, `make docs`, the `slow` marker), remove "No ruff or mypy configuration exists yet", and the Docs section (stubs replaced, RTD on 3.13 via uv).
- [ ] **Step 8:** Commit `chore: configure ruff, mypy, pytest and API docs; fix findings`; push `tooling`; open PR into `main`.

### Task 1b: README

Branch: `readme`, from `tooling`, PR base `tooling`.

**Files:**
- Modify: `README.md`, `CLAUDE.md`; possibly `.claude/design/2026-12-19-sazerac-design.md` (see Step 1)

- [ ] **Step 1:** List every "v2 desires" and "questions" item in the current README that the design does not already cover. **Show the list to the user** and ask, per item, whether it goes into `.claude/design/sazerac-v2-ideas.md` (create it if needed) or is dropped. Apply the answers.
- [ ] **Step 2:** Replace `README.md` with: the name and a one-paragraph purpose (from design §1), status (pre-alpha, API changing), install with uv (`uv sync --extra dev`), how to run `make check`, license. Put a `<!-- github-only -->` marker before any GitHub-only content, because `docs/index.md` includes the README up to that marker. No old names (UNITY, SCOPE, SECRET, SUPERCLASS, SPACE).
- [ ] **Step 3:** Update `CLAUDE.md`: drop the paragraph calling README a design notebook; point to the design doc instead.
- [ ] **Step 4:** Run `make check`. Expected: all pass.
- [ ] **Step 5:** Commit `docs: replace design-notebook README`; push `readme`; open PR with base `tooling`.

### Task 1c: Packaging metadata

Branch: `packaging`, from `readme`, PR base `readme`. One topic: what the built distribution says about itself.

**Files:**
- Modify: `pyproject.toml`, `uv.lock`, `src/sazerac/__init__.py`, `CLAUDE.md`
- Create: `src/sazerac/py.typed` (empty), `CITATION.cff`, `CHANGELOG.md`, `tests/test_packaging.py`

- [ ] **Step 1: Write failing tests**

```python
def test_version_matches_metadata():
    assert sazerac.__version__ == importlib.metadata.version("sazerac")

def test_py_typed_shipped():
    assert importlib.resources.files("sazerac").joinpath("py.typed").is_file()
```

- [ ] **Step 2:** Run `uv run pytest tests/test_packaging.py -v`. Expected: FAIL.
- [ ] **Step 3:** `pyproject.toml`:
  - `name = "sazerac"`; a one-line `description`; `license = "MIT"`; `license-files = ["LICENSE"]`; `authors = [{name = "Benjamin Rose"}]` (no email); `keywords`; classifiers `Development Status :: 2 - Pre-Alpha`, `Intended Audience :: Science/Research`, `Topic :: Scientific/Engineering :: Astronomy`, `Programming Language :: Python :: 3.12`, `3.13`, `3.14`, `Typing :: Typed` (no `License ::` classifier).
  - `[project.urls]`: `Repository` and `Issues` on `https://github.com/benjaminrose/sazerac`, `Documentation = "https://sazerac.readthedocs.io"`.
  - `build-system.requires = ["hatchling>=1.27"]` (needed for SPDX `license`).
  - Dependencies: lower bounds only, no upper caps; `pymc>=6.0` and `arviz>=1.1` (PyMC 5.x returns the old `InferenceData`); keep `click` (CLI is a goal); add a `jax` extra with `numpyro` and `blackjax` for GPU sampling.
- [ ] **Step 4:** `sazerac/__init__.py` sets `__version__` from `importlib.metadata.version("sazerac")`; create `py.typed`.
- [ ] **Step 5:** `CITATION.cff` (cff-version 1.2.0): title, abstract (design §1 first paragraph), author Benjamin Rose with `orcid: https://orcid.org/0000-0002-1873-8973`, license MIT, repository URL, version and date matching `pyproject.toml`. `CHANGELOG.md` in Keep a Changelog form with an `## [Unreleased]` section listing the work so far.
- [ ] **Step 6:** Run `uv lock`, `uv run pytest tests/test_packaging.py -v`, `uvx cffconvert --validate`, and `uv build`; then list the wheel and confirm it contains `sazerac/py.typed` and `LICENSE`. Expected: all pass.
- [ ] **Step 7:** Update `CLAUDE.md` (Python ≥ 3.12; changelog rule; version is single-sourced in `pyproject.toml`); run `make check`.
- [ ] **Step 8:** Commit `build: complete packaging metadata, citation and changelog`; push `packaging`; open PR with base `readme`.

### Task 1d: Continuous integration

Branch: `ci`, from `packaging`, PR base `packaging`.

**Files:**
- Create: `.github/workflows/ci.yml`, `.github/CODEOWNERS`, `scripts/smoke_test.py`
- Modify: `CHANGELOG.md`, `CLAUDE.md`

- [ ] **Step 1:** `scripts/smoke_test.py`: imports `sazerac`, prints `sazerac.__version__`, and builds the public objects that exist so far. Run it against the built wheel: `uv build && uv run --isolated --no-project --with dist/*.whl scripts/smoke_test.py`. Expected: prints the version.
- [ ] **Step 2:** `.github/workflows/ci.yml`, triggered on pull requests and pushes to `main`:
  - Job `check`: matrix over every supported Python version (3.12, 3.13, 3.14); `astral-sh/setup-uv`; `uv sync --extra dev --extra docs`; `make check` with slow tests deselected (`-m "not slow"`).
  - Job `package`: `uv build`, then the Step 1 smoke test against the wheel and the sdist.
  - Actions pinned by commit SHA; `permissions: contents: read`; `persist-credentials: false` on checkout.
- [ ] **Step 3:** `.github/CODEOWNERS`: `* @benjaminrose`.
- [ ] **Step 4:** Update `CLAUDE.md` (CI exists; what it runs) and `CHANGELOG.md`; run `make check`.
- [ ] **Step 5:** Commit `ci: run checks and wheel smoke test on pull requests`; push `ci`; open PR with base `packaging`. Confirm the workflow runs on the PR and passes. Tell the user that branch protection on `main` (require the `check` and `package` jobs, require code-owner review) is a repository setting they turn on.

### Task 2: Prior declarations

Branch: `priors`, from `ci`, PR base `ci`.

**Files:**
- Create: `src/sazerac/priors.py`
- Test: `tests/test_priors.py`

**Interfaces:**
- Produces:
  - `class Prior` (abstract, frozen dataclass base) with `to_pymc(self, name: str, dims: str | tuple[str, ...] | None = None) -> pytensor.tensor.TensorVariable`, called inside a `pm.Model` context.
  - Frozen dataclasses: `Normal(mu: float, sigma: float)`, `HalfNormal(sigma: float)`, `HalfCauchy(beta: float)`, `Uniform(lower: float, upper: float)`, `TanAngle(lower: float, upper: float)`.
  - `TanAngle.to_pymc` creates `f"{name}_angle" ~ Uniform(lower, upper)` and returns `pm.Deterministic(name, tan(angle))`.
  - `Prior.to_spec(self) -> dict[str, Any]` returns `{"dist": <class name>, **fields}`; `priors.from_spec(spec: Mapping[str, Any]) -> Prior` rebuilds it, raising `ValueError` for an unknown `dist` or field.

- [ ] **Step 1: Write failing tests**

```python
def test_normal_creates_named_variable():
    with pm.Model() as m:
        Normal(0.0, 1.0).to_pymc("a")
    assert "a" in m.named_vars

def test_tan_angle_is_deterministic_of_angle():
    with pm.Model() as m:
        TanAngle(-1.4, 1.4).to_pymc("slope")
    assert "slope_angle" in m.named_vars
    assert "slope" in [v.name for v in m.deterministics]

def test_invalid_bounds_raise():
    with pytest.raises(ValueError):
        Uniform(1.0, 0.0)
    with pytest.raises(ValueError):
        HalfNormal(-1.0)

@pytest.mark.parametrize("p", [Normal(0.0, 1.0), HalfCauchy(0.1), TanAngle(-1.4, 1.4)])
def test_prior_spec_roundtrip(p):
    assert from_spec(p.to_spec()) == p

def test_prior_spec_unknown_dist_raises():
    with pytest.raises(ValueError, match="Gamma"):
        from_spec({"dist": "Gamma", "alpha": 1.0})
```

- [ ] **Step 2:** Run `uv run pytest tests/test_priors.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement the classes in `src/sazerac/priors.py`; validate parameters in `__post_init__`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Add `sazerac.priors` to `docs/reference.md`; update `CLAUDE.md` Architecture with the prior declarations; run `make check`.
- [ ] **Step 6:** Commit `feat: add prior declarations`; push `priors`; open PR with base `ci`.

### Task 3: Component interfaces, registry, Normal population, standardizations

Branch: `components`, from `priors`, PR base `priors`.

**Files:**
- Create: `src/sazerac/components.py`, `src/sazerac/populations.py`, `src/sazerac/standardizations.py`
- Test: `tests/test_components.py`

**Interfaces:**
- Consumes: `Prior`, `priors.from_spec` (Task 2).
- Produces:
  - `class Component`: class attributes `kind: ClassVar[str]` (`"population"`, `"standardization"`, `"cosmology"`) and `params: ClassVar[dict[str, Prior]]`; `__init__(self, priors: Mapping[str, Prior] | None = None)` raising `ValueError` for unknown keys (message lists valid names); `resolved_priors(self) -> dict[str, Prior]`; `settings(self) -> dict[str, Any]` (non-prior constructor arguments, JSON-safe; default `{}`); `to_spec(self) -> dict[str, Any]` returning `{"type": <registered name>, "priors": {all resolved priors as specs}, **settings}`.
  - Registry: concrete subclasses register on class creation (`__init_subclass__`) under `(kind, cls.__name__)`, or a `name=` class keyword. Registering a different class under an existing `(kind, name)` raises `ValueError`. `components.from_spec(kind: str, spec: Mapping[str, Any]) -> Component` rebuilds a component, raising `ValueError` for an unknown type or key. A `type` containing `:` is an import path (`"mypkg.dust:MyDust"`): import the module, check the class is a `Component` of that `kind` (registering it on import), and raise `ValueError` naming the path if the import fails or the class is not one. `to_spec()` writes a user component (one defined outside `sazerac`) as its import path so the spec reloads it. `components.registered(kind: str) -> list[str]`.
  - `@dataclass(frozen=True) class GaussianForm: mean: TensorLike; sigma: TensorLike` (later plans add `GaussianMixtureForm`, `ExponentialForm`).
  - `class Population(Component)`: `form(self, **params: TensorVariable) -> GaussianForm`; `draw(self, rng: np.random.Generator, size: int, **params: float) -> np.ndarray`.
  - `class Normal(Population)`: `params = {"mu": priors.Normal(0.0, 1.0), "sigma": priors.HalfNormal(1.0)}`.
  - Closed-form shift descriptions: `@dataclass(frozen=True) class LinearShift: slope: TensorLike`; `@dataclass(frozen=True) class BrokenLinearShift: slope_low: TensorLike; slope_high: TensorLike; break_point: TensorLike`.
  - `class Standardization(Component)`: `magnitude_shift(self, true_value: TensorLike, **params: TensorLike) -> TensorLike` (the shift added to m_B); `marginal_form(self, **params: TensorLike) -> LinearShift | BrokenLinearShift | None` (`None` means the builder integrates numerically). Both must agree; a test checks `magnitude_shift` against the form.
  - `class Linear(Standardization)`: `params = {"slope": priors.TanAngle(-1.4, 1.4)}`; shift `slope * t`.
  - `class BrokenLinear(Standardization)`: `params = {"slope_low": TanAngle(-1.4, 1.4), "slope_high": TanAngle(-1.4, 1.4), "break_point": priors.Normal(0.0, 1.0)}`; `__init__(..., break_point: float | None = None)`, where a float fixes the break (dropped from `params`, kept in `settings`). Shift is continuous and reduces to `Linear` when the slopes are equal: `slope_low * t` for `t < b`, `slope_low * b + slope_high * (t − b)` for `t ≥ b`.
  - `class Quadratic(Standardization)`: `params = {"slope": TanAngle(-1.4, 1.4), "curvature": priors.Normal(0.0, 0.5)}`; shift `slope * t + curvature * t**2`; `marginal_form` returns `None`.
- Assumed defaults (change if you disagree): break prior `Normal(0, 1)` and curvature prior `Normal(0, 0.5)`, both suited to x1-scaled latents; users override for color.

- [ ] **Step 1: Write failing tests**

```python
def test_unknown_prior_override_raises():
    with pytest.raises(ValueError, match="mean"):
        populations.Normal(priors={"mean": priors.Normal(0, 1)})

def test_override_replaces_default():
    p = populations.Normal(priors={"sigma": priors.HalfNormal(0.5)})
    assert p.resolved_priors()["sigma"] == priors.HalfNormal(0.5)
    assert p.resolved_priors()["mu"] == priors.Normal(0.0, 1.0)

def test_normal_form_and_draw():
    f = populations.Normal().form(mu=0.5, sigma=2.0)
    assert (f.mean, f.sigma) == (0.5, 2.0)
    x = populations.Normal().draw(np.random.default_rng(1), 100_000, mu=0.5, sigma=2.0)
    assert abs(x.mean() - 0.5) < 0.05 and abs(x.std() - 2.0) < 0.05

@pytest.mark.parametrize("std, params", [
    (standardizations.Linear(), {"slope": 0.2}),
    (standardizations.BrokenLinear(), {"slope_low": 0.1, "slope_high": 0.3, "break_point": 0.5}),
])
def test_shift_matches_marginal_form(std, params):
    t = np.linspace(-3, 3, 61)
    # evaluate the form's piecewise-linear shift and compare with magnitude_shift
    ...

def test_broken_linear_equal_slopes_is_linear():
    t = np.linspace(-3, 3, 61)
    b = standardizations.BrokenLinear().magnitude_shift(t, slope_low=0.2, slope_high=0.2, break_point=0.7)
    assert np.allclose(b, 0.2 * t)

def test_fixed_break_not_a_parameter():
    s = standardizations.BrokenLinear(break_point=0.0)
    assert "break_point" not in s.resolved_priors() and s.settings() == {"break_point": 0.0}

def test_quadratic_has_no_closed_form():
    assert standardizations.Quadratic().marginal_form(slope=0.1, curvature=0.05) is None

def test_component_spec_roundtrip():
    c = standardizations.BrokenLinear(priors={"slope_low": priors.TanAngle(-1.0, 1.0)}, break_point=0.0)
    assert components.from_spec("standardization", c.to_spec()).to_spec() == c.to_spec()

def test_unknown_component_name_raises():
    with pytest.raises(ValueError, match="Cubic"):
        components.from_spec("standardization", {"type": "Cubic", "priors": {}})

def test_import_path_component(tmp_path, monkeypatch):
    (tmp_path / "userpkg.py").write_text(
        "from sazerac.standardizations import Standardization\n"
        "class Cubic(Standardization):\n"
        "    params = {}\n"
        "    def magnitude_shift(self, t, **p): return 0.01 * t**3\n"
        "    def marginal_form(self, **p): return None\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    c = components.from_spec("standardization", {"type": "userpkg:Cubic", "priors": {}})
    assert c.to_spec()["type"] == "userpkg:Cubic"

def test_bad_import_path_raises():
    with pytest.raises(ValueError, match="nopkg:Thing"):
        components.from_spec("standardization", {"type": "nopkg:Thing", "priors": {}})

def test_duplicate_registration_raises():
    with pytest.raises(ValueError, match="Linear"):
        class Linear(standardizations.Standardization):  # noqa: F811
            params = {}
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement the three modules.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Add the three modules to `docs/reference.md`; update `CLAUDE.md` Architecture (components, registry and spec dicts, closed-form versus quadrature standardizations); run `make check`.
- [ ] **Step 6:** Commit `feat: add component interfaces, registry, Normal population and standardizations`; push `components`; open PR with base `priors`.

### Task 4: Sampled cosmology

Branch: `sampled-cosmology`, from `components`, PR base `components`.

**Files:**
- Rewrite: `src/sazerac/cosmology.py` (old `LambdaCDM`, `wCDM`, `w0waCDM` wrappers are removed; design step 7 re-adds them as sampled models)
- Rewrite: `tests/test_cosmology.py`
- Modify: `tests/test_sazerac.py`, `pyproject.toml` (open the old-combiner window, Global Constraints)

**Interfaces:**
- Consumes: `Component` (Task 3), `priors.Uniform`.
- Produces:
  - `class Cosmology(Component)`: `H0_REF: ClassVar[float] = 70.0`; `E(self, z: TensorVariable, **params: TensorVariable) -> TensorVariable`; `distmod(self, z: np.ndarray, **params: TensorVariable) -> TensorVariable` (flat-universe numerical integral of 1/E from 0 to each z, then μ = 5 log10(d_L / 10 pc)); `astropy(self, **values: float) -> astropy.cosmology.FLRW`.
  - `class FlatLambdaCDM(Cosmology)`: `params = {"Om0": priors.Uniform(0.0, 1.0)}`; E(z) = sqrt(Om0 (1+z)^3 + 1 − Om0).
  - `class Fixed(Cosmology)`: `__init__(self, cosmology: astropy.cosmology.FLRW)`; `params = {}`; `distmod` returns a constant from AstroPy; `settings()` returns the AstroPy cosmology's parameters (`H0`, `Om0`, and so on) so it round-trips through a spec.
- Integration scheme is the builder's call (design §12) but must meet the tolerance test and evaluate on a grid that extends past `max(z)`.

- [ ] **Step 1: Write failing tests**

```python
@pytest.mark.parametrize("Om0", [0.1, 0.3, 0.5])
def test_flat_lcdm_matches_astropy(Om0):
    z = np.geomspace(0.01, 2.5, 50)
    mu = FlatLambdaCDM().distmod(z, Om0=pt.constant(Om0)).eval()
    ref = FlatLambdaCDM().astropy(Om0=Om0).distmod(z).value
    assert np.max(np.abs(mu - ref)) < 1e-4

def test_distmod_rejects_nonpositive_z():
    with pytest.raises(ValueError):
        FlatLambdaCDM().distmod(np.array([0.0, 0.1]), Om0=pt.constant(0.3))

def test_distmod_gradient_finite():
    Om0 = pt.scalar("Om0")
    mu = FlatLambdaCDM().distmod(np.array([0.1, 1.0]), Om0=Om0).sum()
    assert np.isfinite(pytensor.grad(mu, Om0).eval({Om0: 0.3}))

def test_fixed_matches_astropy():
    c = astropy.cosmology.FlatLambdaCDM(H0=70, Om0=0.3)
    assert np.allclose(Fixed(c).distmod(np.array([1.0])).eval(), 44.1002376, atol=1e-6)
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Open the old-combiner window (Global Constraints). Update `CLAUDE.md` (Cosmology bullet; remove "the cosmology is not sampled" from limitations; note the window in Known Breakage); run `make check`.
- [ ] **Step 6:** Commit `feat: sample cosmology with in-graph distance modulus`; push `sampled-cosmology`; open PR with base `components`, noting the old-combiner window in the description.

### Task 5: SNData core form

Branch: `sndata-core`, from `sampled-cosmology`, PR base `sampled-cosmology`.

**Files:**
- Rewrite: `src/sazerac/sndata.py`, `tests/test_sndata.py`
- Modify: `tests/data/test_data.csv` (rename `m` → `m_B`; add `m_B_err` in place of `m_err`; keep `x1_err`, `c_err`)

**Interfaces:**
- Produces `class SNData`:
  - `__init__(self, table: astropy.table.Table, observables: Sequence[str], covariance: np.ndarray, redshift: str = "z", survey: str | None = None)`; `covariance` has shape `(n_sn, k, k)` in `observables` order.
  - `@classmethod from_table(cls, data: str | Path | dict | pandas.DataFrame | Table, observables: Sequence[str], errors: Mapping[str, str], covariances: Mapping[tuple[str, str], str] | None = None, redshift: str = "z", survey: str | None = None, **read_kwargs: Any) -> SNData`. `errors` maps each observable to its error column (required for every observable); `covariances` maps observable pairs to covariance columns.
  - Properties: `n_sn: int`, `observables: tuple[str, ...]`, `values: np.ndarray` `(n_sn, k)`, `covariance: np.ndarray`, `z: np.ndarray`, `survey_labels: np.ndarray` (all `"default"` when `survey` is None), `table: Table`.
  - `save(self, path: str | Path, **kwargs: Any) -> None` (writes the table).
- Validation raises `ValueError` naming the column or SN index for: missing column; NaN in a used column; error ≤ 0; non-symmetric or non-positive-definite covariance; z ≤ 0; an observable without an error column.

- [ ] **Step 1: Write failing tests**

```python
CSV = "tests/data/test_data.csv"
ERR = {"m_B": "m_B_err", "x1": "x1_err", "c": "c_err"}

def test_from_csv_diagonal_covariance():
    d = SNData.from_table(CSV, ["m_B", "x1", "c"], errors=ERR)
    assert d.covariance.shape == (3, 3, 3)
    assert d.covariance[0, 1, 1] == pytest.approx(0.1**2)
    assert d.covariance[0, 1, 2] == 0.0

def test_pairwise_covariance_column():
    t = Table.read(CSV); t["cov_x1_c"] = [0.001, 0.0, -0.002]
    d = SNData.from_table(t, ["m_B", "x1", "c"], errors=ERR, covariances={("x1", "c"): "cov_x1_c"})
    assert d.covariance[0, 1, 2] == d.covariance[0, 2, 1] == pytest.approx(0.001)

@pytest.mark.parametrize("bad", [np.nan, 0.0, -0.1])
def test_bad_error_value_raises(bad):
    t = Table.read(CSV); t["x1_err"][1] = bad
    with pytest.raises(ValueError, match="x1_err"):
        SNData.from_table(t, ["m_B", "x1", "c"], errors=ERR)

def test_non_positive_definite_raises():
    t = Table.read(CSV); t["cov_x1_c"] = [1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="0"):
        SNData.from_table(t, ["m_B", "x1", "c"], errors=ERR, covariances={("x1", "c"): "cov_x1_c"})

def test_missing_error_for_observable_raises():
    with pytest.raises(ValueError, match="c"):
        SNData.from_table(CSV, ["m_B", "x1", "c"], errors={"m_B": "m_B_err", "x1": "x1_err"})

def test_nonpositive_redshift_raises(): ...   # set t["z"][0] = 0.0, expect ValueError match "z"
def test_accepts_dataframe_and_dict(): ...    # same CSV via pandas and dict gives equal values
def test_save_roundtrip(tmp_path): ...        # save then from_table gives equal values
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Update `CLAUDE.md` (SNData bullet; remove the m/m_err placeholder note from Known Breakage); run `make check`.
- [ ] **Step 6:** Commit `feat: SNData core form with observables and per-SN covariance`; push `sndata-core`; open PR with base `sampled-cosmology`.

### Task 6: SNTheory declarations (single population)

Branch: `sntheory-core`, from `sndata-core`, PR base `sndata-core`.

**Files:**
- Rewrite: `src/sazerac/sntheory.py`, `tests/test_sntheory.py`
- Create: `src/sazerac/spec.py`, `tests/test_spec.py`

**Interfaces:**
- Consumes: `Population`, `Standardization`, `Prior` (Tasks 2 to 3).
- Produces:
  - `@dataclass(frozen=True) class SNPopulation: name: str; distributions: Mapping[str, Population] = {}; slopes: Mapping[str, Standardization] = {}` (use `field(default_factory=dict)`).
  - `class SNTheory`: `__init__(self, magnitude: str = "m_B", distributions: Mapping[str, Population] | None = None, slopes: Mapping[str, Standardization] | None = None, absolute_magnitude: Prior = priors.Normal(-19.0, 0.5), dispersion: Prior = priors.HalfCauchy(0.1), populations: Sequence[SNPopulation] = ())`.
  - `standardized_observables(self) -> tuple[str, ...]`: observables with a latent distribution, in declaration order.
  - `resolved(self) -> dict[str, dict[str, tuple[Component, bool]]]`: population name → property key (`"x1"`, `"x1_slope"`) → (component, is_own). With no populations given, one implicit population `"all"`.
  - `summary(self) -> str`: a table of property × population with cells `shared` or `own`.
  - `to_spec(self) -> dict[str, Any]` and `@classmethod from_spec(cls, spec: Mapping[str, Any]) -> SNTheory`, using component and prior specs.
  - `spec.SPEC_VERSION: int = 1`; `spec.model_to_spec(theory: SNTheory, cosmology: Cosmology) -> dict[str, Any]` returning `{"spec_version": 1, "theory": ..., "cosmology": ...}`; `spec.model_from_spec(spec: Mapping[str, Any]) -> tuple[SNTheory, Cosmology]`, raising `ValueError` for a missing or unsupported `spec_version` and for unknown keys at any level.
- Validation (`ValueError`): a slope for an observable with no distribution; a population property not declared anywhere; duplicate population names; `magnitude` listed in `distributions`.

- [ ] **Step 1: Write failing tests**

```python
def tripp():
    return SNTheory(distributions={"x1": Normal(), "c": Normal()},
                    slopes={"x1": Linear(), "c": Linear()})

def test_standardized_observables_order():
    assert tripp().standardized_observables() == ("x1", "c")

def test_implicit_single_population_all_shared():
    r = tripp().resolved()
    assert list(r) == ["all"] and all(not own for _, own in r["all"].values())

def test_population_override_marked_own():
    t = SNTheory(distributions={"x1": Normal()}, slopes={"x1": Linear()},
                 populations=[SNPopulation("a", distributions={"x1": Normal()})])
    assert t.resolved()["a"]["x1"][1] is True and t.resolved()["a"]["x1_slope"][1] is False

def test_slope_without_distribution_raises():
    with pytest.raises(ValueError, match="c"):
        SNTheory(distributions={"x1": Normal()}, slopes={"c": Linear()})

def test_summary_lists_properties():
    s = tripp().summary()
    assert "x1_slope" in s and "shared" in s

# tests/test_spec.py
def test_model_spec_roundtrip():
    theory = SNTheory(distributions={"x1": Normal(), "c": Normal()},
                      slopes={"x1": BrokenLinear(break_point=0.0), "c": Quadratic()})
    spec = model_to_spec(theory, FlatLambdaCDM())
    t2, c2 = model_from_spec(spec)
    assert model_to_spec(t2, c2) == spec

def test_wrong_spec_version_raises():
    spec = model_to_spec(tripp(), FlatLambdaCDM()) | {"spec_version": 99}
    with pytest.raises(ValueError, match="99"):
        model_from_spec(spec)

def test_unknown_nested_key_raises():
    spec = model_to_spec(tripp(), FlatLambdaCDM())
    spec["theory"]["colour"] = {}
    with pytest.raises(ValueError, match="colour"):
        model_from_spec(spec)
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Add `sazerac.spec` to `docs/reference.md`. Update `CLAUDE.md` (SNTheory bullet: properties and slopes keyed by observable, populations with shared-by-default resolution; spec dicts and `SPEC_VERSION`); run `make check`.
- [ ] **Step 6:** Commit `feat: SNTheory with populations, shared-by-default properties and spec round-trip`; push `sntheory-core`; open PR with base `sndata-core`.

### Task 7a: Builder (closed-form marginals) and Sazerac combiner

Branch: `builder`, from `sntheory-core`, PR base `sntheory-core`.

**Files:**
- Create: `src/sazerac/builder.py`, `src/sazerac/diagnostics.py`, `tests/synthetic.py`
- Rewrite: `src/sazerac/sazerac.py`, `src/sazerac/__init__.py`, `tests/test_sazerac.py`
- Modify: `pyproject.toml` (close the old-combiner window), `docs/reference.md`, `CLAUDE.md`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `builder.build_model(data: SNData, theory: SNTheory, cosmology: Cosmology, name: str = "sazerac") -> pm.Model`. Coords: `"sn"` (row index), `"observable"` (`(theory.magnitude, *theory.standardized_observables())`). Variable names: `"M_B"`, `"sigma_int"`, `f"{obs}_{param}"` for population parameters (`"x1_mu"`, `"x1_sigma"`), `f"{obs}_slope"` for slopes, cosmology params by their own name (`"Om0"`). Shared properties have no population prefix; later plans prefix population-own parameters with `f"{population}_"`.
  - The observed variable is named `"obs"` with dims `("sn",)` for the pointwise log-likelihood (one term per SN; the marginal over latents).
  - `diagnostics.ConvergenceReport` (frozen dataclass): `max_rhat: float`, `min_ess_bulk: float`, `n_divergent: int`, `ok: bool`; `diagnostics.check_convergence(idata: xarray.DataTree, rhat_max: float = 1.01, ess_min: float = 400.0) -> ConvergenceReport`.
  - `class Sazerac`: `__init__(self, data: SNData, theory: SNTheory, cosmology: Cosmology, name: str = "sazerac")` validates (every observable in `theory.magnitude` and `theory.standardized_observables()` is in `data.observables`; otherwise `ValueError` naming it and listing available ones) and builds; `model: pm.Model` attribute; `sample(self, draws: int = 1000, tune: int = 1000, chains: int = 4, nuts_sampler: str = "nutpie", random_seed: int | None = None, **kwargs: Any) -> xarray.DataTree` (always stores the pointwise log-likelihood; stores `spec.model_to_spec(theory, cosmology)` as a JSON string in the result's `attrs["sazerac_spec"]`, design §5.5; runs `check_convergence` and `warnings.warn` when not ok); `summary(self) -> str` (theory summary plus priors and cosmology).
  - `sazerac/__init__.py` exports exactly `SNData`, `SNTheory`, `SNPopulation`, `Sazerac`, `FlatLambdaCDM`, `Fixed` and the modules `priors`, `populations`, `standardizations`. `Normal` exists in both `priors` and `populations`, so neither is exported at top level; tests import `from sazerac.populations import Normal` and `from sazerac.standardizations import Linear`.
  - `tests/synthetic.py`: `TRUTH: dict[str, float]` = `{"M_B": -19.3, "x1_mu": 0.0, "x1_sigma": 1.0, "c_mu": 0.0, "c_sigma": 0.1, "x1_slope": -0.15, "c_slope": 3.0, "sigma_int": 0.1, "Om0": 0.3}`; `make_single_population(n_sn: int, seed: int, truth: Mapping[str, float] = TRUTH) -> SNData` with z ~ U(0.01, 1.2), errors m_B 0.05, x1 0.2, c 0.03 and cov(x1, c) = 0.001.

Marginal likelihood (the algorithm the signatures do not determine). Order observables as o = (m_B, t₁, …, t_K) for latent properties u_k ~ N(μ_k, σ_k²). The builder writes `"obs"` as an observed `pm.CustomDist` with dims `("sn",)` whose logp is the per-SN marginal below, so it lands in the pointwise log-likelihood (a `pm.Potential` would not).

All linear (slopes s_k):

```text
mean_i = (mu(z_i) + M_B + Σ_k s_k μ_k,  μ_1, …, μ_K)
A      = [[s_1 … s_K], I_K]            # (K+1) × K
S_pop  = A · diag(σ_k²) · Aᵀ
Σ_i    = C_i + S_pop + diag(sigma_int², 0, …, 0)
logp_i = log MvNormal(o_i; mean_i, Σ_i)
```

One broken-linear latent j (slopes s_lo, s_hi, break b), the rest linear. Marginalize the linear latents as above, leaving o | u_j ~ N(α_p + β_p u_j, Σ_r) on each piece p ∈ {lo, hi}, with β_p = s_p e_m + e_j and α_p absorbing the piece's offset (α_hi includes (s_lo − s_hi) b in the m_B component). Then, per piece:

```text
mean_p = α_p + β_p μ_j ;  Σ_p = Σ_r + σ_j² β_p β_pᵀ
λ_p    = 1/σ_j² + β_pᵀ Σ_r⁻¹ β_p
m_p    = (μ_j/σ_j² + β_pᵀ Σ_r⁻¹ (o − α_p)) / λ_p          # u_j | o, piece p
logp_i = logsumexp( log N(o; mean_lo, Σ_lo) + log Φ((b − m_lo) √λ_lo),
                    log N(o; mean_hi, Σ_hi) + log Φ((m_hi − b) √λ_hi) )
```

Use a numerically stable log normal CDF (`pt.special.log_ndtr` or PyMC's `normal_lcdf`). More than one broken-linear latent on one SN is handled in Task 7b (quadrature over the extra ones). The data's observable order may differ from the coordinate order; reorder `values` and `covariance` to match.

- [ ] **Step 1: Write failing tests**

```python
def tripp(): ...  # as in Task 6

def test_missing_observable_raises():
    data = make_single_population(20, seed=0)
    theory = SNTheory(distributions={"X1": Normal()}, slopes={"X1": Linear()})
    with pytest.raises(ValueError, match="X1"):
        Sazerac(data, theory, FlatLambdaCDM())

def test_model_variables_and_pointwise_obs():
    s = Sazerac(make_single_population(20, seed=0), tripp(), FlatLambdaCDM())
    assert {"M_B", "sigma_int", "x1_mu", "x1_slope", "c_slope", "Om0", "obs"} <= set(s.model.named_vars)
    assert s.model.named_vars_to_dims["obs"] == ("sn",)

def test_marginal_logp_matches_scipy():
    # fix all parameters at TRUTH and compare model logp of "obs" per SN with
    # scipy.stats.multivariate_normal built from the all-linear formula
    ...

@pytest.mark.parametrize("b", [-1.0, 0.0, 1.5])
def test_broken_linear_logp_matches_numerical_integral(b):
    # x1 standardized by BrokenLinear(break_point=b); compare per-SN logp with
    # scipy.integrate.quad over u_x1 of N(o | u) N(u | mu, sigma²); atol 1e-8
    ...

def test_far_break_equals_linear():
    # break 10 sigma beyond the data: logp and gradient finite, equal to the
    # Linear model's logp within 1e-8
    ...

@pytest.mark.parametrize("n", [1, 5])
def test_tiny_dataset_finite_logp(n):
    s = Sazerac(make_single_population(n, seed=1), tripp(), FlatLambdaCDM())
    assert np.isfinite(s.model.compile_logp()(s.model.initial_point()))

@pytest.mark.slow
def test_recovers_truth():
    s = Sazerac(make_single_population(500, seed=2), tripp(), FlatLambdaCDM())  # all linear
    idata = s.sample(draws=500, tune=500, chains=2, random_seed=3)
    post = idata.posterior
    for k, v in TRUTH.items():
        assert abs(float(post[k].median()) - v) < 4 * float(post[k].std()), k
    assert "obs" in idata.log_likelihood
    theory, cosmo = model_from_spec(json.loads(idata.attrs["sazerac_spec"]))
    assert model_to_spec(theory, cosmo) == model_to_spec(tripp(), FlatLambdaCDM())
```

- [ ] **Step 2:** Run `uv run pytest tests/test_sazerac.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `diagnostics.py`, `builder.py`, `sazerac.py`, `synthetic.py`; update `__init__.py`.
- [ ] **Step 4:** Run the tests, including slow. Expected: PASS.
- [ ] **Step 5:** Close the old-combiner window (remove the mypy exclude; the rewritten test file has no module xfail). Add `sazerac.builder` and `sazerac.diagnostics` to `docs/reference.md`. Update `CLAUDE.md`: Overview (no old names remain in code), Architecture (builder and marginal likelihood), current limitations, Known Breakage (drop the old-combiner window and the broken-linear xfail note; `test_updating_sntheory` goes with the rewritten test file). The CLI stub (`__main__.py`, xfail `test_main.py`) stays until design build step 8. Run `make check`, including slow tests.
- [ ] **Step 6:** Commit `feat: build and sample single-population model with closed-form marginals`; push `builder`; open PR with base `sntheory-core`.

### Task 7b: Quadrature marginalization

Branch: `quadrature`, from `builder`, PR base `builder`.

**Files:**
- Create: `src/sazerac/quadrature.py`, `tests/test_quadrature.py`
- Modify: `src/sazerac/builder.py`, `tests/synthetic.py`, `CLAUDE.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `Standardization.marginal_form` returning `None`, the Task 7a closed-form marginal.
- Produces:
  - `quadrature.gauss_hermite(n: int) -> tuple[np.ndarray, np.ndarray]` (nodes and log-weights for ∫ f(u) N(u; 0, 1) du).
  - `builder.build_model(..., n_quadrature: int = DEFAULT_NODES)`; `DEFAULT_NODES` set by Step 5's accuracy test.
  - `tests/synthetic.py`: `make_single_population(..., x1_shift: Standardization | None = None)` so data can be drawn with a nonlinear x1 standardization.

Algorithm: the latents needing quadrature are those whose `marginal_form` is `None`, plus any broken-linear latents after the first. For each SN, centre and scale the nodes on the conditional of each such latent given that SN's own measurement of it (N(μ_k, σ_k²) combined with its measurement variance C_kk). At each node (tensor-product grid for more than one latent), the quadrature latents are fixed values, so the remaining latents use the Task 7a closed form; combine nodes with logsumexp of log-weights plus the node logp, including the prior-to-proposal density ratio from re-centring.

- [ ] **Step 1: Write failing tests**

```python
@pytest.mark.parametrize("x1_err", [0.02, 0.2, 2.0])          # narrow to wide conditional
def test_quadratic_logp_matches_reference(x1_err):
    # Quadratic on x1; per-SN logp vs scipy.integrate.quad (epsabs 1e-12); atol 1e-6
    ...

def test_two_quadrature_latents():
    # Quadratic on x1 and on c (tensor-product grid) vs scipy.integrate.dblquad; atol 1e-6
    ...

def test_broken_inside_quadrature():
    # BrokenLinear on x1 (closed form) and Quadratic on c (quadrature) vs dblquad; atol 1e-6
    ...

def test_quadrature_gradient_finite():
    ...

@pytest.mark.slow
def test_recovers_quadratic_truth():
    # 500 SNe drawn with Quadratic(x1); curvature truth 0.05 recovered within 4 posterior std
    ...
```

- [ ] **Step 2:** Run `uv run pytest tests/test_quadrature.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `quadrature.py` and the builder path.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Pick `DEFAULT_NODES`: the smallest n in {8, 12, 16, 24, 32} passing all reference tests at atol 1e-6; record the chosen value and the table of errors in the test file's docstring.
- [ ] **Step 6:** Add `sazerac.quadrature` to `docs/reference.md`; update `CLAUDE.md` (Architecture: hybrid marginalization; how to add a nonlinear standardization) and `CHANGELOG.md`; run `make check`, including slow tests.
- [ ] **Step 7:** Commit `feat: quadrature marginalization for nonlinear standardizations`; push `quadrature`; open PR with base `builder`.

### Task 8: Roman-scale benchmark

Branch: `benchmark`, from `quadrature`, PR base `quadrature`.

**Files:**
- Create: `benchmarks/single_population.py`, `benchmarks/RESULTS.md`

- [ ] **Step 1:** Write `benchmarks/single_population.py`: for three theories (all `Linear`; `BrokenLinear` on x1; `Quadratic` on x1 with `DEFAULT_NODES`), builds the model on `make_single_population(15_000, seed=0)` and reports (a) time to compile, (b) mean time per log-probability-and-gradient evaluation over 200 calls, (c) wall time of `sample(draws=500, tune=500, chains=4)` with nutpie. Prints one line per theory and metric. Importable helpers live in `tests/synthetic.py`.
- [ ] **Step 2:** Run `uv run python benchmarks/single_population.py`. Expected: completes; record the numbers, machine and core count in `benchmarks/RESULTS.md` with the date.
- [ ] **Step 3:** Update `CLAUDE.md` Commands with how to run the benchmark and where results go; run `make check`.
- [ ] **Step 4:** Commit `perf: add Roman-scale single-population benchmark`; push `benchmark`; open PR with base `quadrature`.

### Task 9: Final consistency check

No branch or commit unless a fix is needed (then it goes on `benchmark`).

- [ ] **Step 1:** Read `CLAUDE.md` against the code on `benchmark`; every module, command and limitation it names exists as described.
- [ ] **Step 2:** Run `make check`, including slow tests. Expected: all pass. Report the output and the list of open PRs in merge order.
