# Mixtures and Contaminants Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** approved 2026-12-22, including the contaminant form and the 0.001 limit; built subagent-driven.

**Goal:** Fit several SN Ia populations, outliers and photometric contaminants in one model, identified safely, with membership probabilities and warnings when populations collapse (design build step 4).

**Architecture:** One function returns each SN's log-likelihood per mixture component, using the existing `marginal_logp` once per component. The likelihood is the weighted log-sum-exp of those terms; membership probabilities are the same terms normalized. No discrete variable is sampled.

**Tech Stack:** PyMC 6.5, PyTensor 3.4, ArviZ 1.3, nutpie.

**Spec:** `.claude/design/2026-12-19-sazerac-design.md` (revision 4) §5.1, §5.2, §5.7, §5.10, §6, §8, §10 step 4, §11. Task 1 records the approved decisions as revision 5.

## Decisions

**Settled by the owner (2026-12-22)**

- **Two separate components.** Outliers (bright or faint) are always modeled. Contaminants are modeled only when the data has type probabilities that are not all 1. This replaces the design's single non-Ia component (§5.2, §13).
- **Contaminants follow DES**, not UNITY's outlier Gaussian.
- **Outlier fraction about 1% or less.** Contamination of 5 to 10% in a photometric sample comes from the type probabilities, not from this fraction.
- **A type probability of 0 or 1 is not certain**, because the classifier itself can be wrong.
- **The uncertainty is a fixed limit**: probabilities are limited to 0.01-0.99 or closer to 0 and 1. The value 0.001 is chosen below.
- **S prior** Uniform(0, 10). Vincenzi et al. (2023, arXiv:2111.10382) fitted 0.26, 1.18 and 4.11 +/- 1.44 for three trainings of one classifier.
- **Outliers are on by default**, with `outliers=False` to turn them off. Fraction prior Beta(1, 99), mean 1%, no upper cut.
- **The contaminant distribution must have a functional form**, and must be easy to change as Roman learns about contamination at z > 1.
- **`UserWarning`** when type probabilities are given, are not all 1, and the theory does not use them.
- **`identified_by_priors=True`** keeps its name and needs clear documentation and a tutorial.

**Approved recommendations**

1. **Contaminant form.** The mean offset and scatter of the contaminants' standardized Hubble residuals are each quadratic in redshift, six fitted numbers (Hlozek et al. 2012; Vincenzi et al. 2023, §3.3). DES tested this as the alternative to its simulation-based baseline, and w changed by 0.002 (arXiv:2401.02945, Table 10). Vincenzi et al. warn that it can bias distances at high redshift, where few contaminants are left.
2. **Probability limit 0.001**, that is 0.001-0.999, as a constructor argument (`probability_limit`). See the measurements below.

**How simulations come in later (step 8, not this plan)**

- *First: simulation-informed priors.* Fit the same quadratic form to simulated contaminants and use the result, widened, as the priors. This needs no new model code, and the data can still move the answer.
- *If the form is too simple: a Gaussian mixture fitted to the simulation* in (m_B - mu(z), x1, c), with weights, means and widths that vary smoothly with redshift. It is a functional form, keeps the closed-form likelihood and can describe several SN types and skewed shapes. Fitting m_B - mu(z) instead of the Tripp residual keeps it independent of the slopes assumed in the simulation analysis.
- DES's binned map itself is not used: it is not smooth, and gradient-based sampling needs a smooth density.

## Defaults chosen

Change any of these if you disagree.

- `order_by` names an observable; populations are listed in ascending order of its mean. With fewer than two populations it is ignored, so `replace(populations=())` gives the one-population variant.
- Shared parameters keep today's names (`x1_mu`). A population's own ones get its name as a suffix (`x1_mu_fast`).
- One population is the magnitude reference; others may declare `magnitude_offset` (parameter `M_B_offset_fast`). The design lists offsets in §5.2 but assigns them to no step.
- Extra dispersion per population stays in step 5, as in the design.
- Membership is the posterior mean over at most 1,000 evenly spaced draws. Storing every draw would take about 0.5 GB per component at 15,000 SNe and 4,000 draws.
- Outliers use UNITY's form: an unstandardized, uncorrelated Gaussian centered on the SN Ia mean magnitude, x1 = 0 and c = 0, with fitted widths (Banana Split, arXiv:2601.19854, Table 9).
- Contaminants are standardized with the SN Ia slopes, as DES does by using Tripp distances for every object. Sazerac also needs their x1 and c distributions, which BEAMS does not model: Gaussians with fitted mean and width.
- The quadratics are parameterized by their values at three redshifts: the lowest redshift and the 98th percentile of the SNe with a type probability, and the midpoint of the two, unless `redshifts=` is given. Beyond the outer two, both curves are constant: a few very distant SNe would otherwise stretch them over a range with almost no data. Priors are then in magnitudes. The log of the scatter is the quadratic, so it stays positive; DES makes the scatter itself quadratic.
- SNe without a type probability (NaN or masked) have no contaminant term, only the outlier one. This suits DES's spectroscopic low-z sample.
- "All 1" means that every type probability present is exactly 1. The sample is then treated as spectroscopic.
- Contaminants declared without usable type probabilities: `UserWarning`, and they are left out of the model. For an all-1 column they are left out without a warning.
- The outlier and contaminant models ignore the light-curve quality cuts that truncate x1 and c. Step 8 revisits this on DES data.

## What the prototype showed

Measured 2026-12-22 on an M2 Pro. Each fit is one dataset of 1,000 SNe, so the numbers are indicative.

- **Recovery:** two populations (means -1.2 and 0.5, widths 0.6, 40% fast) with 3% contaminants: means -1.22 and 0.49, fraction 0.395, no divergences, minimum bulk ESS 788, R-hat up to 1.01.
- **Collapse:** the same model on one-population data: R-hat 1.30, 206 divergences. The 5% quantile of the separation is 0.06, against 2.50 for the real two-population data; that of the smallest fraction is 0.010, against 0.32.
- **Cost of logp+grad at 15,000 SNe, linear standardizations:** 30 ms for one population, 58 ms for two, 58 ms for two plus non-Ia, 88 ms for three plus non-Ia.
- **PyMC's `ordered` transform:** equal default means start at -inf, so it needs an explicit increasing start. Its prior draws ignore the order. A `CustomDist` that redraws until ordered fixes this: NUTS and prior draws then agreed to about 0.02.

**Outliers and contaminants separate.** This test fitted the classifier error e as a parameter, an earlier proposal that the fixed limit replaces. Three simulated samples of 1,600 Hubble residuals, one dataset each, without x1 or c. In all of them 95% of classifier outputs were exactly 0 or 1.

| Sample | Truth: outliers, S, e | Fitted outliers | Fitted S | Fitted e |
|---|---|---|---|---|
| All with type probability | 0.01, 2, 0.02 | 0.010 +/- 0.006 | 3.0 +/- 1.3 | 0.020 +/- 0.008 |
| 15% without | 0.01, 2, 0.02 | 0.008 +/- 0.006 | 2.9 +/- 1.2 | 0.014 +/- 0.006 |
| Perfect classifier | 0.01, 1, 0 | 0.009 +/- 0.005 | 1.3 +/- 0.6 | 0.002 +/- 0.002 |

The contaminant offsets were recovered within about 1 standard deviation and the SN Ia mean magnitude within 0.006 mag. There were 0, 0 and 1 divergences, R-hat was at most 1.005, and minimum bulk ESS was 886. S and e are correlated (-0.81 in the first sample): the data fix the number of contaminants better than either parameter.

**The probability limit competes with the outlier fraction.** With a limit d, every SN reported as a certain Ia gets a contaminant weight of about S x d. At S = 10 that is 9% for d = 0.01, but 1% for d = 0.001, equal to the outlier prior mean. Two simulated samples of 1,600 residuals, true S = 2, one dataset each. "Error" is the true rate of confident mistakes.

| Error | Limit | Outliers (truth) | Fitted S | SN Ia mean magnitude |
|---|---|---|---|---|
| 0.2% | 0.01 | 11 +/- 9 (20) | 1.0 +/- 0.3 | 0.000 +/- 0.004 |
| 0.2% | 0.001 | 18 +/- 10 (20) | 2.5 +/- 1.0 | 0.001 +/- 0.004 |
| 0.2% | 0.0001 | 21 +/- 8 (20) | 2.7 +/- 1.3 | 0.001 +/- 0.004 |
| 2% | 0.01 | 9 +/- 8 (11) | 4.2 +/- 0.8 | 0.002 +/- 0.004 |
| 2% | 0.001 | 54 +/- 10 (11) | 6.7 +/- 2.4 | 0.005 +/- 0.004 |
| 2% | 0.0001 | 76 +/- 5 (11) | 2.2 +/- 1.1 | 0.005 +/- 0.004 |

The SN Ia magnitude (truth 0) is recovered in every case. The limit decides only whether confidently misclassified objects are counted as contaminants or as outliers. A limit of 0.01 distorts S for a good classifier; 0.001 does not, and a poor classifier then shows up as a high outlier fraction. All six fits had no divergences and R-hat of at most 1.006.

## Global Constraints

- Python >= 3.12; `make check` passes, slow tests included, before each PR.
- Fully continuous model; no per-SN sampled parameters.
- `"obs"` keeps one pointwise term per SN, marginal over latents, populations and type.
- Building fails when two populations have the same form and neither `order_by` nor `identified_by_priors=True` is given.
- Default prior on fractions: Dirichlet, all concentrations 1.
- Outliers and contaminants carry no selection normalization.
- One-population models keep their parameter names. With `outliers=False` their log-likelihood is unchanged to 1e-10 relative.
- An impossible universe (`distmod` of +inf) still gives exactly -inf per SN, with no NaN in the gradient.
- `obs`'s sampling function must match the likelihood in every task that changes the likelihood.
- `SNTheory.replace` and `Sazerac.replace` take every new `SNTheory` argument, with `None` meaning unchanged. `outliers=False` and `contaminants=False` remove those components. Removing `order_by` needs a new `SNTheory`.
- Unknown or missing spec keys stay errors. `SPEC_VERSION` stays 1, because nothing is released.
- Docstrings: one or two sentences. Every PR updates `CLAUDE.md`, `docs/usage.md` and `CHANGELOG.md`. No attribution trailers.
- Five PRs, one per task, each branching from `main` after the previous one merges.
- Run independent test files in parallel (`pytest -n 4`); slow tests still run.

## Review Focus

1. **A population name that creates a clash**, such as `low` with its own `Linear` slope beside a shared `BrokenLinear` (`x1_slope_low` twice): `ValueError` naming both. Task 1.
2. **An SN far from one component**, such as 50 sigma: finite value and gradient from the log-sum-exp. Tasks 1, 3 and 4.
3. **Type probabilities of 0, 1, NaN and masked in one column:** no NaN in value or gradient, and none treated as certain. Task 4.
4. **`replace(data=...)` moves between a spectroscopic and a photometric sample:** contaminant parameters appear or disappear with the data, and `summary()` says which components are active and why. Task 4.
5. **Populations that share the `order_by` distribution**, for example ones that differ only in slope: the error says what to do instead. Task 1.

---

### Task 1: Several populations (PR A)

**Files:**
- Modify: `src/sazerac/priors.py`, `populations.py`, `sntheory.py`, `sazerac.py`, `builder.py`, `graph.py` (all in `src/sazerac/`)
- Modify: `tests/synthetic.py`, `benchmarks/single_population.py`, `benchmarks/RESULTS.md`
- Create: `tests/test_mixtures.py`
- Test: also `tests/test_priors.py`, `tests/test_sntheory.py`, `tests/test_sazerac.py`, `tests/test_graph.py`, `tests/test_spec.py`
- Modify: the design file (revision 5: the approved decisions, and offsets in step 4; the two non-Ia components in §5.2, §5.7, §6, §8 and §13; the simulation-based contaminant models in step 8, and the Banana Split tutorial and the release skills in the build order)

**Interfaces:**
- Produces:

```python
# priors.py
@dataclass(frozen=True)
class TruncatedNormal(Prior): mu: float; sigma: float; lower: float; upper: float
@dataclass(frozen=True)
class Dirichlet(Prior): concentration: float = 1.0      # symmetric; needs dims
def ordered_normal(name: str, priors: Sequence[Normal], dims: str) -> TensorVariable

# populations.py
class Population: location: ClassVar[str | None] = None  # the mean parameter's name
class Normal(Population): location = "mu"

# sntheory.py
class SNPopulation: ...; magnitude_offset: Prior | None = None
class SNTheory:  # new constructor arguments
    fractions: Dirichlet = Dirichlet()
    order_by: str | None = None
    identified_by_priors: bool = False

# builder.py
def component_names(theory: SNTheory) -> tuple[str, ...]
def component_logps(o: TensorVariable, cov: np.ndarray, offset: TensorVariable,
                    params: Mapping[str, TensorVariable], theory: SNTheory,
                    n_quadrature: int = DEFAULT_NODES) -> TensorVariable
    # (n_sn, n_components); weights included, so logsumexp(axis=1) is the likelihood

# tests/synthetic.py
def make_two_populations(n_sn: int, seed: int, truth: Mapping[str, float] = TWO_TRUTH) -> SNData
```

- [x] **Step 1: Record the approved decisions** in the design as revision 5.
- [ ] **Step 2: Write failing prior tests.** `test_truncated_normal_round_trip_and_bounds` (spec round trip; `lower >= upper` and `sigma <= 0` raise). `test_dirichlet_is_symmetric` (concentration 1 on 3 names gives prior means 1/3 within 0.01; `<= 0` raises). For the ordered prior:

```python
def test_ordered_normal_draws_and_density_agree():
    # priors N(0,1), N(0,1), N(0.5,2); reference: rejection sampling in NumPy
    assert (np.diff(prior_draws, axis=1) > 0).all()
    np.testing.assert_allclose(prior_draws.mean(0), reference.mean(0), atol=0.03)
    assert np.isfinite(model.compile_logp()(model.initial_point()))
```

- [ ] **Step 3: Implement the priors.** `ordered_normal` is a `pm.CustomDist` with the `ordered` transform and `class_name="OrderedNormal"`. Its start is the sorted prior means plus `0.5 * (k - (K-1)/2) * min(sigma)`. Its `random` redraws unordered rows and raises `ValueError` after 10,000 passes, which means the priors contradict the order. Its density omits the constant P(ordered); say so in a comment, because Bayes factors (step 11) need it.
- [ ] **Step 4: Write failing theory tests.**
  - `test_same_form_populations_need_order_by`: error names `order_by` and `identified_by_priors`.
  - `test_order_by_needs_own_normal_prior_in_every_population`: errors for a shared distribution, a component whose `location` is `None`, a non-`Normal` prior on the location, and an unknown observable.
  - `test_order_by_and_identified_by_priors_conflict`.
  - `test_order_by_is_ignored_for_one_population`: `theory.replace(populations=())` builds when the shared distributions are declared.
  - `test_one_population_must_be_the_magnitude_reference`: every population with an offset raises.
  - `test_population_names_are_checked`: empty, non-identifier, `outlier` and `contaminant` raise.
  - Spec round trip and `summary()` include the new fields. The existing `replace()` coverage test passes with the new arguments.
- [ ] **Step 5: Implement the theory changes.** "Same form" means the same component class for every observable, checked for each pair of populations.
- [ ] **Step 6: Write failing builder tests** in `tests/test_mixtures.py`:

```python
def test_mixture_matches_scipy():
    # two linear populations: weights times scipy multivariate_normal per SN
    np.testing.assert_allclose(obs_logp(model, point), expected, rtol=1e-10)

def test_identical_populations_equal_one_population():
    np.testing.assert_allclose(two_logp, one_logp, rtol=1e-10)
```

  - Also: a broken-linear and a quadratic slope owned by one population match a sum of one-population models.
  - An SN 50 sigma from one population has finite value and gradient.
  - An impossible universe gives exactly -inf.
  - The name clash of Review Focus 1 raises.
  - `PerformanceWarning` names each population that has a kinked slope beside a closed-form break.
  - `test_mixture_draws_match_likelihood`: mean and variance of 200,000 `obs` draws for one SN match the analytic mixture within 5 standard errors.
- [ ] **Step 7: Implement the builder.** `obs` takes `offset` (mu(z) + M_B) and every named parameter as `CustomDist` parameters; its logp rebuilds the name-to-tensor mapping and calls `component_logps`. The ordered vector is `<obs>_<location>_ordered`, with one Deterministic per population (`x1_mu_fast`); fractions are the vector `fraction` with dims `population`. Keep the +inf handling outside the log-sum-exp. A one-population model skips the log-sum-exp and `fraction`.
- [ ] **Step 8: Graph.** A population's own parameters go in a box `Population: fast`; `fraction` and ordered vectors go in `Populations`. `graph_layout` currently leaves every vector to the "Data and likelihood" plates, so extend it to vectors that have a group. Test the exact boxes for a two-population model.
- [ ] **Step 9: Recovery test (slow).** 1,000 SNe with the prototype's truth: `check_convergence` passes and every truth is within 4 posterior standard deviations. Use up to 2,000 draws if ESS is short; do not loosen the check.
- [ ] **Step 10: Benchmark.** Add `--theory two_populations` and record a 15,000-SN run.
- [ ] **Step 11: Docs, `make check`, commit.** A usage section "Keeping populations apart" covers, in this order: why two populations of the same form can swap labels; `order_by="x1"` as the normal choice, with an example; and `identified_by_priors=True` for when your own priors already separate them, with an example and what goes wrong if they do not. It states that priors which keep populations apart bias a test of whether they are distinct. The docstring and the build error for a missing choice give both options in one sentence each and link to the section.

### Task 2: Gaussian-mixture population forms (PR B)

A user can then declare a population whose own distribution is a sum of Gaussians, which the design offers as the route for shapes with no closed form.

**Files:**
- Modify: `src/sazerac/populations.py`, `src/sazerac/builder.py`
- Test: `tests/test_mixtures.py`

**Interfaces:**
- Consumes: `component_logps` from Task 1.
- Produces:

```python
@dataclass(frozen=True)
class GaussianMixtureForm:
    weights: Sequence[TensorLike]; means: Sequence[TensorLike]; sigmas: Sequence[TensorLike]
# Population.form(**params) -> GaussianForm | GaussianMixtureForm
```

- [ ] **Step 1: Write failing tests** with a test-only component of two fixed-weight Gaussians. The logp matches a SciPy sum. Mixtures on both x1 and c give the four-term product. A one-term mixture equals `GaussianForm`. Unequal lengths raise `ValueError`. Draws match as in Task 1 Step 6.
- [ ] **Step 2: Implement.** `component_logps` expands the product over observables inside each population and sums back, so the output still has one column per population. No built-in component uses the form yet.
- [ ] **Step 3: Docs** (cost grows as the product of term counts), `make check`, commit.

### Task 3: Outliers (PR C)

**Files:**
- Create: `src/sazerac/contaminants.py`, `tests/test_contaminants.py`
- Modify: `src/sazerac/sntheory.py`, `sazerac.py`, `builder.py`, `priors.py`, `__init__.py`, `docs/reference.md`
- Test: also `tests/test_graph.py`, `tests/test_spec.py`, and existing tests that need `outliers=False`

**Interfaces:**
- Consumes: `component_logps`, `TruncatedNormal`.
- Produces:

```python
# priors.py
@dataclass(frozen=True)
class Beta(Prior): alpha: float; beta: float

# contaminants.py
class Outliers(Component):       # kind = "outliers"
    def __init__(self, widths: Mapping[str, Prior] | None = None,
                 priors: Mapping[str, Prior] | None = None) -> None

# sntheory.py: outliers: Outliers | Literal[False] = Outliers()
# component_names() appends "outlier" after the populations
```

| Parameter | Default prior |
|---|---|
| `outlier_fraction` | Beta(1, 99) |
| `outlier_sigma` | TruncatedNormal(0.5, 0.5, 0.2, 2) |
| `outlier_x1_sigma` | TruncatedNormal(3, 3, 1, 10) |
| `outlier_c_sigma` | TruncatedNormal(0.5, 0.5, 0.1, 1) |

- [ ] **Step 1: Write failing tests.**
  - The logp matches a SciPy sum: (1 - f) times the population term plus f times a Gaussian with diagonal covariance plus the measurement covariance.
  - `outliers=False` reproduces the pre-task log-likelihood to 1e-10 relative, and `replace(outliers=False)` removes the component.
  - An observable with no default width raises and names it; `widths={"s": ...}` fixes it. `widths` merges with the defaults.
  - An SN 5 mag too bright and one 5 mag too faint have equal outlier terms, with finite gradients.
  - An impossible universe still gives -inf. `obs` draws match the likelihood. Spec round trip. Graph box `Outliers`.
- [ ] **Step 2: Implement.** The outlier term reuses `marginal_logp` with zero slopes and its own magnitude width in place of `sigma_int`. Its log weight goes to its column and log(1 - f) to every population column. A one-population model with outliers uses the log-sum-exp but has no `fraction`.
- [ ] **Step 3: Recovery test (slow).** 1,000 SNe with 1% outliers, half bright and half faint: `outlier_fraction` and `Om0` within 4 standard deviations.
- [ ] **Step 4: Benchmark** one population with outliers at 15,000 SNe, since this becomes the default model. Record it in `RESULTS.md`.
- [ ] **Step 5: Docs, `make check`, commit.** The changelog says that the default model now includes outliers.

### Task 4: Photometric contaminants and type probabilities (PR D)

**Files:**
- Modify: `src/sazerac/contaminants.py`, `sndata.py`, `sntheory.py`, `sazerac.py`, `builder.py`, `docs/usage.md`
- Test: `tests/test_contaminants.py`, `tests/test_sndata.py`, `tests/test_graph.py`, `tests/test_spec.py`

**Interfaces:**
- Consumes: `component_logps`, `TruncatedNormal`.
- Produces:

```python
# contaminants.py
class ContaminantTerm(NamedTuple):              # one Gaussian of the distribution
    weight: TensorLike; magnitude: GaussianForm  # relative to mu(z) + M_B
    observables: Mapping[str, GaussianForm]; standardized: bool
class Contaminants(Component, abstract=True):   # kind = "contaminants"; replaceable
    probability_limit: float = 0.001             # instances may override; written to the spec
    def terms(self, z: np.ndarray, observables: tuple[str, ...], **params) -> Sequence[ContaminantTerm]
    def scale(self, z: np.ndarray, **params) -> TensorLike   # S per SN; default: one constant
class PolynomialContaminants(Contaminants):
    def __init__(self, redshifts: tuple[float, float, float] | None = None,
                 probability_limit: float = 0.001,
                 slopes: Mapping[str, Standardization] | None = None,
                 distributions: Mapping[str, Population] | None = None,
                 priors: Mapping[str, Prior] | None = None) -> None
def contaminant_weight(type_probability: np.ndarray, scale, limit: float) -> TensorVariable  # (n_sn,)

# sndata.py: type_probability: str | None = None in both constructors
SNData.type_probability -> np.ndarray | None  # P(Ia); NaN where an SN has none
SNData.is_photometric -> bool                 # some type probability is present and below 1

# sntheory.py: contaminants: Contaminants | Literal[False] = False
# component_names(theory, data) appends "contaminant" last when it is active
# component_logps gains `z` and `type_probability` (NumPy arrays) after `cov`
# builder.py: parameter_priors and parameter_groups gain a required `data` argument
```

| Parameter | Default prior |
|---|---|
| `contaminant_offset` (3 redshifts) | Normal(1, 1) each |
| `contaminant_sigma` (3 redshifts) | TruncatedNormal(1, 0.5, 0.2, 3) each |
| `contaminant_x1_mu`, `contaminant_x1_sigma` | Normal(0, 1), TruncatedNormal(1, 1, 0.2, 5) |
| `contaminant_c_mu`, `contaminant_c_sigma` | Normal(0, 0.2), TruncatedNormal(0.15, 0.15, 0.02, 1) |
| `contaminant_scale` | Uniform(0, 10) |

The offset prior is centered on 1 mag fainter because bright objects now belong to the outlier component; Jones et al. (2018, arXiv:1710.00846) describe core-collapse SNe as 1 to 2 mag fainter than SNe Ia. All of these widths are assumed defaults.

- [ ] **Step 1: Write failing data tests.** Values outside [0, 1] raise and name the SN. NaN and masked entries mean "none". The array is read-only. An all-NaN column behaves as if absent. `is_photometric` is false for no column, all 1, and a mix of 1 and NaN.
- [ ] **Step 2: Implement the data role.**
- [ ] **Step 3: Write failing weight tests.** With P the type probability, S the scale and d the limit:

```python
q = np.clip(1 - P, d, 1 - d)
w = S * q / (1 - q + S * q)     # Kessler & Scolnic 2017, Eqs. 6 and 7
# checked for P in (0, 1e-8, 0.3, 0.99, 1), S in (0.1, 1, 10), d in (0.001, 0.01), rtol 1e-12
# P = 1 gives w > 0 and P = 0 gives w < 1; gradients in S are finite
# NaN P gives w = 0 with zero gradient; a limit outside (0, 0.5) raises ValueError
```

- [ ] **Step 4: Implement `contaminant_weight`**, with safe inputs for the NaN entries.
- [ ] **Step 5: Write failing component and builder tests.**
  - Weights per SN: outlier f, contaminant (1 - f)w, populations (1 - f)(1 - w) times their fractions; they sum to 1.
  - The logp matches a SciPy sum, with the offset and scatter quadratics evaluated by `np.polyfit` through the three redshifts.
  - Slopes default to the shared ones. If a population owns a slope and there is no shared one, the build fails and asks for `slopes=` on the contaminants.
  - Repeated or unordered `redshifts` raise; so do data with fewer than three distinct redshifts and no `redshifts`.
  - Warnings, once per build: photometric data without `contaminants`; `contaminants` with no type probabilities. No warning for an all-1 column. Neither unused case creates contaminant parameters.
  - `replace(data=...)` in both directions (Review Focus 4).
  - An impossible universe still gives -inf, also for SNe with NaN type probability.
  - `obs` draws match the likelihood for SNe with different type probabilities.
  - Spec round trip, including a user `Contaminants` by import path. Graph box `Contaminants`.
  - `test_new_contaminant_model_needs_no_builder_change`: a component defined in the test file, with two Gaussian terms, offsets linear between five redshifts (as in Jones et al. 2017) and S varying with redshift, builds, samples from its prior and matches a SciPy sum.
- [ ] **Step 6: Implement.** The builder uses only `terms`, `scale` and `probability_limit`; nothing in it may refer to `PolynomialContaminants`.
- [ ] **Step 7: Recovery tests (slow).** 1,000 SNe, 8% contaminants 1 mag fainter, 1% outliers, 15% of SNe without a type probability, S = 2, a 0.2% rate of confident classifier mistakes, and 90% of classifier outputs exactly 0 or 1. `Om0`, `M_B`, `outlier_fraction` and `contaminant_scale` are within 4 standard deviations, and the expected number of contaminants is within 20% of the truth. Fitting without contaminants shifts `M_B` or `Om0` by more than fitting with them.
- [ ] **Step 8: Docs, `make check`, commit.** A usage section "Spectroscopic and photometric samples" says which components are active for which data, that spectroscopic SNe in a mixed sample should have a blank type probability, what S and the probability limit mean, that a high outlier fraction can point to a poor classifier, the known limit of the polynomial at high redshift, and how to write another `Contaminants` component.

### Task 5: Mixture diagnostics, membership and model comparison (PR E)

**Files:**
- Modify: `src/sazerac/diagnostics.py`, `builder.py`, `sazerac.py`
- Create: `tests/test_mixture_diagnostics.py`, `docs/tutorials/populations.md`
- Modify: `docs/usage.md`, `docs/index.md`

**Interfaces:**
- Consumes: `component_names(theory, data)`, `component_logps`.
- Produces:

```python
# diagnostics.py
class MixtureWarning(UserWarning): ...
@dataclass(frozen=True)
class MixtureReport:
    separation: dict[tuple[str, str], float]   # 5% quantile per pair of populations
    fraction: dict[str, float]                 # 5% quantile per population
    switched: tuple[str, ...]                  # populations whose chains disagree
    ok: bool
def check_mixture(idata: xarray.DataTree, theory: SNTheory) -> MixtureReport
# builder.py
def membership(idata: xarray.DataTree, data: SNData, theory: SNTheory,
               cosmology: Cosmology, max_draws: int = 1000) -> xarray.Dataset
# results: idata["membership"]["probability"], dims ("sn", "component")
```

Definitions:

- **Separation** of two populations in one observable is |mu_a - mu_b| / sqrt((sigma_a^2 + sigma_b^2) / 2). A pair's separation in each draw is the largest over observables that either population owns.
- **Merged:** its 5% quantile is below 1. **Empty:** a fraction's 5% quantile is below 0.02. The prototype gives 0.06 and 0.010 for a collapsed fit, against 2.50 and 0.32 for a real one.
- **Switched:** for any pair of chains, the medians of the ordered mean differ by more than half the distance between adjacent populations' overall medians. With `identified_by_priors`, every owned mean is checked.

- [ ] **Step 1: Write failing report tests** on hand-made posteriors: well separated, merged, empty, and one chain swapped. Each sets only its own flag, and the warning text names the populations.
- [ ] **Step 2: Implement `check_mixture`.** `sample()` calls it when there are two or more populations and warns with `MixtureWarning`, in addition to `ConvergenceWarning`. Populations that differ only in slope have no separation: report the fraction alone and say so.
- [ ] **Step 3: Write failing membership tests.** Rows sum to 1 within 1e-12. For a one-draw posterior, values equal weights times SciPy densities, normalized. A very bright SN has outlier probability above 0.99. The components are those of `component_names`; a contaminant with no type probability has probability 0.
- [ ] **Step 4: Implement `membership`.** Compile `component_logps` once, average the normalized probabilities over the chosen draws, and store the result as a group. Average probabilities, not logs, since the mean probability is the posterior probability. Skip it when there is only one component.
- [ ] **Step 5: Mode-collapse acceptance test (slow, design §8).** One-population data, 1,000 SNe, fitted with one and two populations. The two-population fit raises `MixtureWarning`, and LOO does not prefer it: its `elpd` exceeds the one-population value by less than 2 standard errors of the difference. On two-population data the preference reverses, by more than 2 standard errors.
- [ ] **Step 6: Benchmark** a 15,000-SN fit of two populations plus outliers and contaminants, with membership time reported separately. Record it in `RESULTS.md`.
- [ ] **Step 7: Docs.** Add a usage section comparing 1, 2 and 3 populations with `az.compare`. Explain that a collapsed fit usually also fails convergence, and that this is evidence for fewer populations and not a reason to run longer.
- [ ] **Step 8: Tutorial** `docs/tutorials/populations.md`, on simulated data: fit one and two populations, see the build error when no ordering is chosen, use `order_by`, then `identified_by_priors=True` with priors that separate the populations and with priors that do not, and read the warnings, membership and LOO table. The printed output comes from a real run. Issue #38 keeps the DES and Banana Split tutorials. Run `make check`, commit.

## Risks

- **Sampling time.** One population at 15,000 SNe took 302 s (500 draws, 500 tuning steps). Two populations cost about 1.9 times as much per gradient and may need more steps, so expect at least 10 minutes. Task 1 Step 10 measures it.
- **Broken-linear slopes in several populations** multiply an already slow case: two `BrokenLinear` terms cost 1.35 s per gradient for each population. `PerformanceWarning` reports this per population (Task 1 Step 6).
- **The default model costs more.** Outliers add a second mixture term to every fit. The prototype suggests up to 1.9 times the gradient time of today's one-population model; Task 3 Step 4 measures it.
- **Outliers and contaminants overlap.** Both are broad, so a few faint objects can move between them. The prototype recovered both, but it knew the true form of each.
- **Contaminant realism.** A Gaussian at each redshift does not describe core-collapse SNe fully, and the polynomial is weakest at high redshift. The true test is the DES acceptance run in step 8. For Roman, both the distribution and S may need to change with redshift at z > 1: a constant S assumes that the classifier is equally well calibrated at every redshift.
