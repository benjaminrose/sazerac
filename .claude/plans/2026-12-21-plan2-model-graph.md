# Model Graph Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `Sazerac.graph()` and `Sazerac.save_graph(path)` show the sampled PyMC model with its parameters grouped by role (design build step 3b).

**Architecture:** First the builder gains what PyMC needs to graph the model: a sampling function for `obs` and the `observations` data node as an `obs` input. Then a new `sazerac.graph` module takes nodes, edges and plates from `pymc.model_graph.ModelGraph` and wraps scalar nodes in labeled role boxes, using a per-parameter group label that the builder now records alongside each prior.

**Tech Stack:** PyMC 6.3 (`pymc.model_graph`), graphviz (Python package, core dependency) and the Graphviz `dot` program for rendered formats.

**Spec:** `.claude/design/2026-12-19-sazerac-design.md` §5.10 (revision 3), with §5.5, §9, §11 and §13.

## Global Constraints

- Python >= 3.12; ruff (E, F, I, B, UP; line length 88), mypy and pytest pass via `make check`.
- `graphviz` is a core dependency (floor `graphviz>=0.21`, the current release); the `dot` program is a documented system requirement, never a Python dependency.
- The graph shows the model that is sampled: nodes and edges come from `pymc.model_graph.ModelGraph(model)`, never drawn by hand.
- Building the graph never samples.
- `.dot` output works without `dot`; `.svg`, `.pdf`, `.png` need `dot`, and a missing `dot` raises an error naming how to install it (`brew install graphviz`, `conda install -c conda-forge graphviz`, `apt install graphviz`).
- Sampling results and pointwise log-likelihoods are unchanged by this plan.
- Docstrings: one or two sentences, type hints carry the interface.
- Every commit updates `CLAUDE.md` where it describes changed behavior; every PR adds a line under `## [Unreleased]` in `CHANGELOG.md`.
- Two PRs, stacked: PR A (Task 1) into `main`, PR B (Tasks 2 and 3) into PR A's branch. Branch from freshly fetched `main`. No attribution trailers.

## Review Focus

1. Nonlinear standardizations in the sampling function (Quadratic, BrokenLinear with free break): draws must follow `magnitude_shift`, not a linear approximation. Test in Task 1.
2. `Fixed` cosmology: no cosmology parameters, so no Cosmology box, and the graph still builds. Test in Task 2.
3. `BrokenLinear(break_point=0.0)` (fixed break): no `x1_break_point` node, and the remaining slope nodes land in the standardization box. Test in Task 2.
4. A user component with its own parameter names, registered outside `sazerac`: its parameters are grouped by the observable and role it is attached to. Test in Task 2.
5. `save_graph` with an uppercase extension (`.SVG`), an unsupported extension, or a missing `dot`: lower-case handling, `ValueError` listing supported extensions, and the install message respectively. Test in Task 3.

---

### Task 1: `obs` sampling function and `observations` input (PR A)

**Files:**
- Modify: `src/sazerac/builder.py` (`build_model`)
- Test: `tests/test_builder_random.py` (new)
- Modify: `CLAUDE.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `build_model(data, theory, cosmology, name, n_quadrature) -> pm.Model` (existing); `Standardization.magnitude_shift(true_value, **params)` (works on NumPy).
- Produces: `model["obs"]` supports `pm.draw`, `pm.sample_prior_predictive` and `pm.sample_posterior_predictive`; `("obs", "observations")` is an edge of `ModelGraph(model).edges()`; `pm.model_to_graphviz(model)` runs.

- [ ] **Step 1: Write the failing tests** in `tests/test_builder_random.py`:

```python
def test_model_to_graphviz_runs():
    model = build_model(make_single_population(20, 1), tripp(), FlatLambdaCDM())
    pm.model_to_graphviz(model)  # raised NotImplementedError before

def test_observations_feed_obs():
    model = build_model(make_single_population(20, 1), tripp(), FlatLambdaCDM())
    assert ("obs", "observations") in ModelGraph(model).edges()

def test_prior_predictive_shape():
    model = build_model(make_single_population(20, 1), tripp(), FlatLambdaCDM())
    with model:
        pp = pm.sample_prior_predictive(draws=50, random_seed=1)
    assert pp.prior_predictive["obs"].shape == (1, 50, 20)
    assert np.isfinite(pp.prior_predictive["obs"]).all()

def test_obs_draws_match_tripp_moments():
    # Parameters fixed at TRUTH with pm.do; 5 SNe, 20,000 draws.
    # Expected per SN: mean = mu(z) + M_B + x1_slope * x1_mu + c_slope * c_mu,
    # var = sigma_int**2 + x1_slope**2 * x1_sigma**2 + c_slope**2 * c_sigma**2 + cov[i, 0, 0]
    # with mu(z) from astropy FlatLambdaCDM(H0=70, Om0=0.3). Assert each SN's sample mean
    # within 4 standard errors and sample variance within 5 % of expected.

@pytest.mark.parametrize("std", [Quadratic(), BrokenLinear()])
def test_obs_draws_follow_nonlinear_shift(std):
    # x1 standardized by std, params fixed with pm.do (Quadratic: slope -0.15,
    # curvature 0.05; BrokenLinear: slope_low -0.2, slope_high -0.05, break 0.0).
    # Reference: independent NumPy simulation of the generative model (t ~ N(mu, sigma),
    # m = mu(z) + M_B + std.magnitude_shift(t, **params) + c_slope * c_true
    # + N(0, sigma_int) + measurement noise from cov[:, 0, 0]), 200,000 draws.
    # Assert per-SN means agree within 4 combined standard errors.
```

`tripp()`, the fixed-parameter values and `make_single_population` come from `tests/test_sazerac.py` and `tests/synthetic.py`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_builder_random.py -v`
Expected: FAIL; `NotImplementedError: Attempted to run random on the CustomDist 'CustomDist_obs'`, and the edge test fails.

- [ ] **Step 3: Implement in `build_model`**

- Keep the `pm.Data("observations", ...)` tensor and pass `observations[:, 1:]` as an extra `CustomDist` parameter; `logp` uses that argument instead of the NumPy constant `values[:, 1:]`.
- Add `random(*args, rng: np.random.Generator, size: tuple[int, ...] | None) -> np.ndarray` to the `CustomDist`. It unpacks `args` in the same order as `logp`, then per SN draws each latent true value from N(mean, sigma), forms the true magnitude `offset + Σ magnitude_shift(t) + N(0, sigma_int)` (a standardization of `None` adds no shift), adds measurement noise drawn from the full per-SN covariance `cov` over all observables, and returns the magnitude column. `size` of `None` means `(n_sn,)`.
- The returned draw is the marginal of m_B under the declared model, not conditioned on the observed x1 and c; say so in the `build_model` docstring, and warn there that a drawn m_B must not be paired with the observed x1 or c (the standardization trend would look washed out). Decided by the user 2026-12-21. Full joint predictive draws of every observable come with `simulate()` (design step 8).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_builder_random.py -v`
Expected: PASS.

- [ ] **Step 5: Run the full checks**

Run: `make check`
Expected: all pass; existing logp tests (`tests/test_sazerac.py`, `tests/test_quadrature.py`) unchanged, which shows the `observations` input did not change the likelihood.

- [ ] **Step 6: Update docs and commit**

In `CLAUDE.md`, replace the limitation "`"obs"` has no `random`, so prior and posterior predictive sampling are not available yet" with a sentence on the sampling function and its marginal-m_B meaning, and replace the step-3 note that `observations` is "recorded for provenance only" with: `observations[:, 1:]` (the non-magnitude columns) is an `obs` input; the magnitude column is still `obs`'s observed value. Add a CHANGELOG line.

```bash
git add src/sazerac/builder.py tests/test_builder_random.py CLAUDE.md CHANGELOG.md
git commit -m "feat: sampling function for obs; observations data feeds obs"
```

Open PR A into `main`.

---

### Task 2: Parameter groups and `graph()` (PR B)

**Files:**
- Modify: `src/sazerac/builder.py` (`parameter_priors`, new `parameter_groups`)
- Create: `src/sazerac/graph.py`
- Modify: `src/sazerac/sazerac.py` (`Sazerac.graph`)
- Modify: `pyproject.toml`, `uv.lock` (`graphviz>=0.21` in `dependencies`)
- Test: `tests/test_graph.py` (new)
- Modify: `docs/reference.md` (`sazerac.graph` automodule block), `CLAUDE.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 1's graphable model.
- Produces:
  - `builder.parameter_groups(theory: SNTheory, cosmology: Cosmology) -> dict[str, str]`: parameter name to group label, same keys and order as `parameter_priors`.
  - Group labels (exact): `"Intrinsic SN"` for `M_B` and `sigma_int`; `f"Cosmology: {type(cosmology).__name__}"`; `f"{obs} population: {type(pop).__name__}"`; `f"{obs} standardization: {type(std).__name__}"`.
  - `graph.graph_layout(model: pm.Model, groups: Mapping[str, str]) -> dict[str, list[str]]`: group label to the scalar node names in it, in model order. A node `<name>_angle` whose `<name>` is in `groups` joins that group. Scalar nodes not covered go to `"Other"`. Nodes with dims are not in the layout; they stay in PyMC's plates.
  - `graph.model_graph(model: pm.Model, groups: Mapping[str, str], **kwargs: Any) -> graphviz.Digraph`: nodes, edges and plates from `ModelGraph(model)` (`get_plates`, `edges`; node styling from `pymc.model_graph.update_node_formatters`), with one `subgraph` named `f"cluster_{label}"` and labeled `label` per layout group, and PyMC's dimensioned plates (`observations`, `obs`) nested inside one `subgraph "cluster_Data and likelihood"` (design §5.10's data and likelihood group). `kwargs` accepts `var_names` and `graph_attr`, passed to `ModelGraph` and `graphviz.Digraph`.
  - `Sazerac.graph(**kwargs: Any) -> graphviz.Digraph`: `model_graph(self.model, parameter_groups(self.theory, self.cosmology), **kwargs)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_graph.py`:

```python
def test_parameter_groups_tripp():
    assert parameter_groups(tripp(), FlatLambdaCDM()) == {
        "M_B": "Intrinsic SN", "sigma_int": "Intrinsic SN",
        "Om0": "Cosmology: FlatLambdaCDM",
        "x1_mu": "x1 population: Normal", "x1_sigma": "x1 population: Normal",
        "x1_slope": "x1 standardization: Linear",
        "c_mu": "c population: Normal", "c_sigma": "c population: Normal",
        "c_slope": "c standardization: Linear",
    }

def test_layout_puts_angles_with_slopes():
    s = Sazerac(make_single_population(20, 1), broken_theory(None), FlatLambdaCDM())
    layout = graph_layout(s.model, parameter_groups(s.theory, s.cosmology))
    assert layout["x1 standardization: BrokenLinear"] == [
        "x1_slope_low_angle", "x1_slope_high_angle", "x1_break_point",
        "x1_slope_low", "x1_slope_high",
    ]  # order as created in the model
    assert "Other" not in layout

def test_fixed_break_has_no_break_node():          # Review Focus 3
    s = Sazerac(make_single_population(20, 1), broken_theory(0.0), FlatLambdaCDM())
    layout = graph_layout(s.model, parameter_groups(s.theory, s.cosmology))
    assert "x1_break_point" not in sum(layout.values(), [])
    assert "Other" not in layout

def test_fixed_cosmology_has_no_cosmology_box():   # Review Focus 2
    s = Sazerac(make_single_population(20, 1), tripp(), Fixed(AstropyFlatLambdaCDM(H0=70, Om0=0.3)))
    layout = graph_layout(s.model, parameter_groups(s.theory, s.cosmology))
    assert not any(k.startswith("Cosmology") for k in layout)
    s.graph()

def test_user_component_grouped_by_role():         # Review Focus 4
    # A Population subclass defined in the test module (registered under a unique
    # name, registry restored afterwards with components._snapshot_registry /
    # _restore_registry) with params {"center": ..., "width": ...}, used for x1.
    # Assert x1_center and x1_width map to "x1 population: <ClassName>".

def test_graph_has_role_clusters_and_obs_edges():
    s = Sazerac(make_single_population(20, 1), tripp(), FlatLambdaCDM())
    src = s.graph().source
    for label in ["Intrinsic SN", "Cosmology: FlatLambdaCDM",
                  "x1 population: Normal", "c standardization: Linear"]:
        assert f'subgraph "cluster_{label}"' in src
    assert 'subgraph "cluster_Data and likelihood"' in src
    assert "observations -> obs" in src
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_graph.py -v`
Expected: FAIL with `ImportError` for `parameter_groups` and `sazerac.graph`.

- [ ] **Step 3: Implement**

- `uv add "graphviz>=0.21"`.
- In `builder.py`, record each parameter's group label where `parameter_priors` records its owner, and expose it as `parameter_groups`; `parameter_priors` and the collision error are unchanged.
- Write `src/sazerac/graph.py` with `graph_layout` and `model_graph` as specified in Interfaces, without PyMC's private helpers.
- Add `Sazerac.graph`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_graph.py -v`
Expected: PASS.

- [ ] **Step 5: Run the full checks, then commit**

Run: `make check` (expected: all pass). Add `sazerac.graph` to `docs/reference.md`; in `CLAUDE.md` add `graph.py` to the Architecture list and `graphviz` to the dependencies it names; add a CHANGELOG line.

```bash
git add src/sazerac/builder.py src/sazerac/graph.py src/sazerac/sazerac.py pyproject.toml uv.lock tests/test_graph.py docs/reference.md CLAUDE.md CHANGELOG.md
git commit -m "feat: model graph grouped by role (Sazerac.graph)"
```

---

### Task 3: `save_graph`, CI Graphviz and user docs (PR B)

**Files:**
- Modify: `src/sazerac/graph.py` (`save_graph`), `src/sazerac/sazerac.py` (`Sazerac.save_graph`)
- Modify: `.github/workflows/ci.yml` (install Graphviz in job `check`)
- Modify: `docs/usage.md`, `CLAUDE.md`, `CHANGELOG.md`
- Test: `tests/test_graph.py`

**Interfaces:**
- Consumes: `model_graph`, `Sazerac.graph` (Task 2).
- Produces:
  - `graph.save_graph(graph: graphviz.Digraph, path: str | os.PathLike[str]) -> pathlib.Path`: writes `path` and returns it. Format is the lower-cased extension; supported: `.dot`, `.gv`, `.svg`, `.pdf`, `.png`. `.dot` and `.gv` write `graph.source` with no `dot` call. Other formats render with `dot`; `graphviz.ExecutableNotFound` becomes `RuntimeError` whose message names the three install commands from Global Constraints and says `.dot` works without it. An unsupported extension raises `ValueError` listing the supported ones. A missing parent directory raises `FileNotFoundError` naming it.
  - `Sazerac.save_graph(path: str | os.PathLike[str], **kwargs: Any) -> pathlib.Path`: `save_graph(self.graph(**kwargs), path)`.
  - `GRAPH_FORMATS: tuple[str, ...] = (".dot", ".gv", ".svg", ".pdf", ".png")` in `sazerac.graph`.

- [ ] **Step 1: Write the failing tests** in `tests/test_graph.py`:

```python
def test_save_dot_without_dot_program(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    out = tripp_sazerac().save_graph(tmp_path / "model.dot")
    assert out.read_text().startswith("digraph")

@pytest.mark.skipif(shutil.which("dot") is None, reason="needs Graphviz dot")
def test_save_svg_uppercase_extension(tmp_path):    # Review Focus 5
    out = tripp_sazerac().save_graph(tmp_path / "model.SVG")
    assert "<svg" in out.read_text()

def test_missing_dot_message(tmp_path, monkeypatch):  # Review Focus 5
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RuntimeError, match="brew install graphviz"):
        tripp_sazerac().save_graph(tmp_path / "model.svg")

def test_unsupported_extension(tmp_path):            # Review Focus 5
    with pytest.raises(ValueError, match=r"\.dot.*\.png"):
        tripp_sazerac().save_graph(tmp_path / "model.jpg")

def test_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope"):
        tripp_sazerac().save_graph(tmp_path / "nope" / "model.dot")
```

`tripp_sazerac()` is a test helper returning `Sazerac(make_single_population(20, 1), tripp(), FlatLambdaCDM())`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_graph.py -k save -v`
Expected: FAIL with `AttributeError: 'Sazerac' object has no attribute 'save_graph'`.

- [ ] **Step 3: Implement** `save_graph` and `Sazerac.save_graph` as specified; render with `graph.render(outfile=path, format=fmt, cleanup=True)` or `graph.pipe(format=fmt)` written to `path`, so the file name is exactly `path`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_graph.py -v`
Expected: PASS (the SVG test skips only where `dot` is absent).

- [ ] **Step 5: CI and docs**

- In `.github/workflows/ci.yml` job `check`, add a step before `uv sync`: `- run: sudo apt-get update && sudo apt-get install -y graphviz`, so the SVG test runs in CI.
- In `docs/usage.md`, add a "Checking the model graph" section: what `graph()` shows (sampled parameters, priors, plates, role boxes), what it cannot show (marginalized latents and μ(z); see `summary()`), `save_graph` formats, and the `dot` install commands.
- `CLAUDE.md`: document `save_graph`, `GRAPH_FORMATS` and the CI Graphviz step. CHANGELOG line.

- [ ] **Step 6: Run the full checks, then commit**

Run: `make check`
Expected: all pass, docs build with no warnings.

```bash
git add src/sazerac/graph.py src/sazerac/sazerac.py tests/test_graph.py .github/workflows/ci.yml docs/usage.md CLAUDE.md CHANGELOG.md
git commit -m "feat: save_graph with dot/svg/pdf/png output; Graphviz in CI"
```

Open PR B into PR A's branch. It closes #16 except the CLI parts (`sazerac check --graph`, `model.dot` / `model.svg` in the run directory), which belong to design step 8; leave #16 open with a comment saying so.
