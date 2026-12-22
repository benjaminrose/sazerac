# Variants and Core Cosmologies Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `replace()` builds a variant of a theory or an analysis in one call, and `FlatwCDM`, `Flatw0waCDM` and curved `LambdaCDM` can be sampled (design build step 3c).

**Architecture:** `SNTheory.replace` rebuilds through the constructor, and `Sazerac.replace` delegates theory arguments to it. In `cosmology.py` the distance integral is split out of `Cosmology.distmod` and given a maximum step, so the flat models only add `E`, while `LambdaCDM` also overrides `distmod` for curvature. A cosmology marks an impossible universe with a distance modulus of +inf, and the builder turns that into zero likelihood.

**Tech Stack:** PyMC 6.3, PyTensor, AstroPy, SciPy (`quad`, tests only).

**Spec:** `.claude/design/2026-12-19-sazerac-design.md` (revision 4) §5.3, §5.5, §8, §10 step 3c, §11.

## Global Constraints

- Python >= 3.12; `make check` (codespell, ruff, mypy, pytest, docs) passes, slow tests included.
- Class names `FlatwCDM`, `Flatw0waCDM`, `LambdaCDM`; parameter names `Om0`, `w0`, `wa`, `Ok0`. No radiation.
- Default priors: `Om0` ~ U(0, 1); `w0` ~ U(-2, 0) in `FlatwCDM`, U(-10, 5) in `Flatw0waCDM`; `wa` ~ U(-20, 10); `Ok0` ~ U(-1.2, 2).
- No step of the distance integral is wider than 0.25 in redshift.
- No Big Bang within the data's redshift range, or a distance beyond the antipode: zero likelihood, never an exception or NaN.
- `distributions` and `slopes` merge by observable; `populations` is replaced as a whole; `name` is kept when not given; the original object is never changed.
- Likelihood values for `FlatLambdaCDM` and `Fixed` change by no more than the integration error the step limit removes.
- Docstrings: one or two sentences, type hints carry the interface.
- Every PR updates `CLAUDE.md` where behavior changed and adds a line under `## [Unreleased]` in `CHANGELOG.md`.
- Two PRs. PR A (Task 1) branches from `main` once #26 is merged, otherwise from `readonly-inputs`, because it rewrites that PR's usage-guide section. PR B (Tasks 2 to 4) branches from PR A. No attribution trailers.

## Review Focus

1. A theory with a customized `dispersion` or slope prior: `replace(slopes=...)` keeps it. Test in Task 1.
2. `replace(theory=t, slopes=...)` and a misspelled argument (`replace(slope=...)`): `TypeError`, not a silent choice. Test in Task 1.
3. A sample with one SN or a wide redshift gap: distances stay accurate at extreme `w0`, `wa`. Test in Task 2.
4. `Ok0` exactly 0 and very small, either sign: value and gradient are finite and continuous. Test in Task 3.
5. An impossible universe with a broken-linear or quadratic standardization, whose log-likelihoods combine several terms: still exactly -inf, not NaN. Test in Task 3.

---

### Task 1: `replace()` (PR A)

**Files:**
- Modify: `src/sazerac/sntheory.py` (`SNTheory`), `src/sazerac/sazerac.py` (`Sazerac`)
- Test: `tests/test_sntheory.py`, `tests/test_sazerac.py`
- Modify: `docs/usage.md`, `CLAUDE.md`, `CHANGELOG.md`

**Interfaces:**
- Produces:

```python
# SNTheory
def replace(self, *, magnitude: str | None = None,
            distributions: Mapping[str, Population] | None = None,
            slopes: Mapping[str, Standardization] | None = None,
            absolute_magnitude: Prior | None = None, dispersion: Prior | None = None,
            populations: Sequence[SNPopulation] | None = None) -> SNTheory
# Sazerac
def replace(self, *, data: SNData | None = None, theory: SNTheory | None = None,
            cosmology: Cosmology | None = None, name: str | None = None,
            **theory_changes: Any) -> Sazerac
```

- [ ] **Step 1: Write the failing tests.** In `tests/test_sntheory.py`:

```python
def test_replace_merges_by_observable_and_keeps_the_rest():
    theory = SNTheory(
        distributions={"x1": populations.Normal(), "c": populations.Normal()},
        slopes={"x1": Linear(), "c": Linear()},
        dispersion=priors.HalfNormal(0.2),
    )
    before = theory.to_spec()
    new = theory.replace(slopes={"x1": BrokenLinear(break_point=0.0)})
    expected = theory.to_spec()
    expected["slopes"]["x1"] = BrokenLinear(break_point=0.0).to_spec()
    assert new.to_spec() == expected
    assert theory.to_spec() == before

def test_replace_populations_as_a_whole():
    theory = SNTheory(
        distributions={"x1": populations.Normal()},
        slopes={"x1": Linear()},
        populations=[SNPopulation("a"), SNPopulation("b")],
    )
    assert [p.name for p in theory.replace(populations=[SNPopulation("d")]).populations] == ["d"]
    assert theory.replace(populations=()).populations == ()
    assert [p.name for p in theory.replace(magnitude="mag").populations] == ["a", "b"]

def test_replace_rejects_unknown_argument():
    with pytest.raises(TypeError, match="slope"):
        SNTheory(distributions={}, slopes={}).replace(slope={})
```

In `tests/test_sazerac.py` (`tripp()` is that file's helper):

```python
def test_replace_cosmology_reuses_data_and_theory():
    a = Sazerac(make_single_population(10, 1), tripp(), FlatLambdaCDM(), name="flat")
    b = a.replace(cosmology=Fixed(Planck18), name="planck")
    assert b.data is a.data and b.theory is a.theory
    assert (a.name, b.name) == ("flat", "planck")
    assert "Om0" in a.model.named_vars and "Om0" not in b.model.named_vars

def test_replace_theory_argument_rebuilds_the_model():
    a = Sazerac(make_single_population(10, 1), tripp(), FlatLambdaCDM(), name="flat")
    b = a.replace(slopes={"x1": BrokenLinear(break_point=0.0)})
    assert b.name == "flat" and b.cosmology is a.cosmology
    assert "x1_slope_low" in b.model.named_vars and "c_slope" in b.model.named_vars

def test_replace_rejects_theory_with_theory_arguments():
    a = Sazerac(make_single_population(10, 1), tripp(), FlatLambdaCDM())
    with pytest.raises(TypeError, match="theory"):
        a.replace(theory=tripp(), slopes={"x1": Linear()})
```

- [ ] **Step 2:** Run `uv run pytest tests/test_sntheory.py tests/test_sazerac.py -k replace -q`. Expected: FAIL, no attribute `replace`.
- [ ] **Step 3: Implement both methods.** `None` means unchanged; test `populations` with `is None`, since `()` is a real value. Merge with `{**self.slopes, **slopes}` so observable order is kept. Build with `type(self)(...)`. `Sazerac.replace` raises `TypeError` when `theory` and `theory_changes` are both given, and otherwise calls `self.theory.replace(**theory_changes)` only when there are changes, so an unchanged theory is the same object.
- [ ] **Step 4:** Run the Step 2 command. Expected: PASS.
- [ ] **Step 5: Docs.** In `docs/usage.md`, "Building a variant of an analysis" uses `analysis.replace(...)` for both the cosmology and the broken-linear example, and drops the `to_spec`/`from_spec` route. Point the read-only error message in `sazerac.py` at `replace()` ("use replace() to build a new one") and update the test that matches its text. Update `CLAUDE.md` and `CHANGELOG.md`. Run every code block in the guide.
- [ ] **Step 6:** Run `make check`. Expected: pass. Commit: `feat: replace() builds a variant of a theory or an analysis`.

### Task 2: Integration-step limit, `FlatwCDM`, `Flatw0waCDM` (PR B)

**Files:**
- Modify: `src/sazerac/cosmology.py`, `src/sazerac/__init__.py`
- Test: `tests/test_cosmology.py`

**Interfaces:**
- Produces: `Cosmology._comoving_integral(self, z: np.ndarray, **params: TensorVariable) -> TensorVariable`, the integral of 1/E from 0 to each `z` (same shape as `z`, which is already checked); module constant `_MAX_STEP = 0.25`; `FlatwCDM` and `Flatw0waCDM`, exported from `sazerac`, each with `E` and `astropy(**values)`.

- [ ] **Step 1: Write the failing tests.**

```python
SAMPLES = [np.array([2.5]), np.array([0.05, 0.08, 2.0]), np.geomspace(0.01, 2.5, 50)]

@pytest.mark.parametrize("z", SAMPLES)
@pytest.mark.parametrize("w0", [-10.0, -1.0, -0.36, 5.0])
@pytest.mark.parametrize("wa", [-20.0, -8.8, 0.0, 10.0])
def test_w0wa_matches_astropy(z, w0, wa):
    values = {"Om0": 0.3, "w0": w0, "wa": wa}
    c = Flatw0waCDM()
    mu = c.distmod(z, **{k: pt.constant(v) for k, v in values.items()}).eval()
    np.testing.assert_allclose(mu, c.astropy(**values).distmod(z).value, rtol=0, atol=2e-6)

@pytest.mark.parametrize("z", SAMPLES)
@pytest.mark.parametrize("w0", [-2.0, -0.8, 0.0])
def test_wcdm_matches_astropy(z, w0): ...  # same assertion for FlatwCDM, values {"Om0": 0.3, "w0": w0}

def test_flat_models_reduce_to_lcdm():
    z = np.array([0.1, 1.0, 2.5])
    ref = FlatLambdaCDM().distmod(z, Om0=pt.constant(0.3)).eval()
    w = FlatwCDM().distmod(z, Om0=pt.constant(0.3), w0=pt.constant(-1.0)).eval()
    np.testing.assert_allclose(w, ref, rtol=0, atol=1e-12)

@pytest.mark.parametrize("cls, expected", [
    (FlatwCDM, {"Om0": priors.Uniform(0, 1), "w0": priors.Uniform(-2, 0)}),
    (Flatw0waCDM, {"Om0": priors.Uniform(0, 1), "w0": priors.Uniform(-10, 5),
                   "wa": priors.Uniform(-20, 10)}),
])
def test_default_priors_and_spec_round_trip(cls, expected):
    c = cls()
    assert dict(c.resolved_priors()) == expected
    rebuilt = components.from_spec("cosmology", c.to_spec())
    assert type(rebuilt) is cls and rebuilt.to_spec() == c.to_spec()
```

- [ ] **Step 2:** Run `uv run pytest tests/test_cosmology.py -q -n 4`. Expected: FAIL, import error.
- [ ] **Step 3: Implement.** Integration edges are 0, the unique redshifts, and equally spaced points that split any gap wider than `_MAX_STEP`; read the cumulative sum at each `z` with `np.searchsorted`. Dark-energy density relative to today: `(1+z)**(3*(1+w0))` for `FlatwCDM`, `(1+z)**(3*(1+w0+wa)) * exp(-3*wa*z/(1+z))` for `Flatw0waCDM`.
- [ ] **Step 4:** Run the Step 2 command. Expected: PASS, including the existing tests unchanged.
- [ ] **Step 5:** Commit: `feat: FlatwCDM and Flatw0waCDM; limit the distance integration step`.

### Task 3: Curved `LambdaCDM` and zero likelihood for impossible universes (PR B)

**Files:**
- Modify: `src/sazerac/cosmology.py`, `src/sazerac/builder.py` (`build_model`), `src/sazerac/__init__.py`
- Test: `tests/test_cosmology.py`, `tests/test_sazerac.py`

**Interfaces:**
- Consumes: `Cosmology._comoving_integral` (Task 2).
- Produces: `LambdaCDM`, exported from `sazerac`. Contract, in the `Cosmology.distmod` docstring: a cosmology that is impossible for the given parameters returns `+inf` for every SN, and `build_model` gives each SN a log-likelihood of `-inf`.

- [ ] **Step 1: Write the failing tests** in `tests/test_cosmology.py`. `curved_mu(Om0, Ok0, z)` is a test helper: `scipy.integrate.quad` of 1/E (`epsabs=epsrel=1e-12`, `points` at the minimum of E² when inside the range), then sin or sinh, then the distance modulus at H0 = 70.

```python
CURVED = [(0.3, 0.16), (0.3, -0.5), (0.1, 0.85), (0.5, 1.8), (0.9, -1.0)]  # (0.1, 0.85) has small, (0.5, 1.8) negative, Omega_Lambda

@pytest.mark.parametrize("Om0, Ok0", CURVED)
@pytest.mark.parametrize("z", SAMPLES)
def test_curved_matches_direct_integration(Om0, Ok0, z):
    mu = LambdaCDM().distmod(z, Om0=pt.constant(Om0), Ok0=pt.constant(Ok0)).eval()
    np.testing.assert_allclose(mu, curved_mu(Om0, Ok0, z), rtol=0, atol=1e-6)

@pytest.mark.parametrize("Om0, Ok0", [(0.3, 0.16), (0.3, -0.5)])
def test_curved_matches_astropy_for_nonnegative_lambda(Om0, Ok0): ...  # against LambdaCDM().astropy(Om0=Om0, Ok0=Ok0), atol 1e-6

@pytest.mark.parametrize("Ok0", [0.0, 1e-12, -1e-12, 1e-5, -1e-5])
def test_curved_is_smooth_through_flat(Ok0):
    z = np.array([0.1, 1.0, 2.5])
    k = pt.dscalar("Ok0")
    mu = LambdaCDM().distmod(z, Om0=pt.constant(0.3), Ok0=k)
    grad = pytensor.grad(mu.sum(), k)
    flat = FlatLambdaCDM().distmod(z, Om0=pt.constant(0.3)).eval()
    np.testing.assert_allclose(mu.eval({k: Ok0}), flat, rtol=0, atol=1e-4)
    assert grad.eval({k: Ok0}) == pytest.approx(grad.eval({k: 1e-3}), rel=1e-2)

def test_no_big_bang_gives_infinite_distance_modulus():
    # Omega_Lambda = 2.1: E^2 is negative at z = 2.5
    mu = LambdaCDM().distmod(np.array([0.1, 2.5]), Om0=pt.constant(0.1), Ok0=pt.constant(-1.2)).eval()
    assert np.all(np.isposinf(mu))
```

and in `tests/test_sazerac.py`, reusing `to_point` for the values:

```python
@pytest.mark.parametrize("x1_slope", [Linear(), BrokenLinear(break_point=0.0), Quadratic()])
def test_impossible_universe_has_zero_likelihood(x1_slope):
    # one SN at z = 2.5 makes (Om0, Ok0) = (0.1, -1.2) impossible
    # assert every element of the obs log-likelihood at that point is exactly -inf,
    # and that it is finite at (0.3, 0.0)
```

- [ ] **Step 2:** Run `uv run pytest tests/test_cosmology.py tests/test_sazerac.py -q -n 4 -k "curved or big_bang or impossible"`. Expected: FAIL.
- [ ] **Step 3: Implement `LambdaCDM`.** With `I` the integral and `x = Ok0 * I**2`, the transverse distance is `I * S(x)`: `S = sinh(sqrt(x))/sqrt(x)` for `x > 0`, `sin(sqrt(-x))/sqrt(-x)` for `x < 0`, and `1 + x/6 + x**2/120 + x**3/5040` for `|x| < 1e-3`. Give `pt.switch` safe inputs in the unused branches, so gradients stay finite. The universe is impossible when E² <= 0 at `1+z` in {1, 1 + max(z), the cubic's stationary point `-2*Ok0/(3*Om0)` clipped to that range}, or when any `S(x) <= 0`, or when `x < -pi**2`. Inside the integral, clamp E² to at least 1e-12. `astropy(**values)` returns `astropy.cosmology.LambdaCDM(H0=H0_REF, Om0=..., Ode0=1 - Om0 - Ok0)`; its docstring says AstroPy's distances fail for ΩΛ < 0.
- [ ] **Step 4: Implement the builder guard.** In `build_model`'s `logp`, replace a non-finite distance offset by 0 before the marginal, then `pt.switch(isfinite(offset), logp, -inf)`. Pointwise values for finite offsets must not change.
- [ ] **Step 5:** Run the Step 2 command, then the full suite. Expected: PASS.
- [ ] **Step 6:** Commit: `feat: curved LambdaCDM; impossible universes have zero likelihood`.

### Task 4: Recovery tests and docs (PR B)

**Files:**
- Test: `tests/test_sazerac.py`
- Modify: `docs/usage.md`, `README.md`, `CLAUDE.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `FlatwCDM`, `Flatw0waCDM`, `LambdaCDM`; `Sazerac.replace` (Task 1); `make_single_population`, `TRUTH`.

- [ ] **Step 1: Write a `slow` recovery test**, parametrized over the three classes with truths `{"w0": -1}`, `{"w0": -1, "wa": 0}` and `{"Ok0": 0}` plus `TRUTH`: 500 SNe, seed 2, `draws=1000, tune=1000, chains=4, random_seed=3`. Assert that every parameter's truth lies inside its central 99.7% interval (the cosmology posteriors are skewed, so not a multiple of the standard deviation), and that max R-hat < 1.05.
- [ ] **Step 2:** Run it, timing each case. If one fails, find out why before touching a threshold: a biased parameter is a bug, a prior-dominated one is a finding to report.
- [ ] **Step 3: Docs.** The `cosmologies` dict in the usage guide's "Fitting several cosmologies" and in the README lists `FlatLambdaCDM`, `FlatwCDM`, `Flatw0waCDM`, `LambdaCDM` and `Fixed(Planck18)`; delete the sentences saying these are planned. State the default priors, that they are wide, and that SNe alone constrain `w0` and `wa` weakly. `CLAUDE.md` describes the `+inf` contract, the step limit and the AstroPy ΩΛ < 0 failure. Run every code block in both files.
- [ ] **Step 4:** Run `make check` with slow tests. Expected: pass. Commit: `docs: fit wCDM, w0waCDM and curved LambdaCDM; recovery tests`.
