# Sazerac Design

Status: approved 2026-12-19. **Revision 2 approved 2026-12-20:** nonlinear standardizations in v1 via hybrid marginalization (§5.2, §6, §7); analysis spec files and a CLI become a goal (§2, §5.8); Python support policy and PyPI distribution (§2, §3, §9); DES-SN5YR as the first target, with a shared outlier and contaminant component and a general selection component (§1, §5, §6, §8); build order updated (§10).

**Revision 3 approved 2026-12-21:** model graph output moves from the v2 ideas into v1 (§5.5, §5.8, §5.10, §9, §10, §11, §13).

**Revision 4 approved 2026-12-21:** `replace()` for building variants (§5.5); flat wCDM, flat w0waCDM and curved ΛCDM move ahead of mixtures, because fitting several cosmologies to the same data and SN theory is the standard analysis (§5.3, §8, §10, §11, §13).

**Revision 5 approved 2026-12-22:** outliers and photometric contaminants become two separate components, with a limit on type probabilities (§5.1, §5.2, §6, §8, §13); how populations are ordered, named and offset (§5.2); simulation-based contaminant models, tutorials and release skills placed in the build order (§10).

## 1. Intent

Sazerac lets a user describe a Type Ia supernova cosmology analysis in astrophysical terms and handles the statistics. The user works with three objects (data, SN theory, cosmology) and selects components by their astrophysical meaning. Sazerac compiles those declarations into a correct hierarchical Bayesian model in PyMC: latent true values, mixtures and their marginalization, selection, systematics and cosmology sampling.

The point is that a new analysis, or a variant of an old one ("split β_R by population", "add a third mode", "swap the dust distribution"), is a small change to a declaration, not a rewrite of a Stan model.

Two kinds of user:

- **Standard users** select built-in components.
- **Advanced users** write their own components (population distribution, standardization, cosmology, systematic, data loader, external likelihood term) against the same public interfaces the built-in components use.

### First targets

1. **Reproduce DES-SN5YR** (DES Collaboration 2024, ApJL 973, L14; methods in Vincenzi et al. 2024, ApJ 975, 86). The model is a single population (Tripp standardization with a host-mass step) plus a contaminant population weighted by photometric classification probabilities (BEAMS). DES corrected selection bias with simulations (BBC); Sazerac models selection in the likelihood, so the target is consistent results, not a replica. The 2025 recalibrated reanalysis is also public and uses the same method, so it is the same spec with different input data.
2. **Rerun the Banana Split analysis** (Rubin, Hoyt, Aldering & Perlmutter 2026, ApJ 1012, 6; UNITY1.8 on Union3.1). Not an exact replica of UNITY1.8: the same physics expressed through Sazerac components, giving consistent results.
3. **Analyze Roman data** afterward.

## 2. Goals, non-goals, anti-goals

**Goals**

- Express the DES-SN5YR model and the Banana Split nominal model and its documented variants by selecting components.
- Handle photometrically classified samples: per-SN type probabilities as input, with misclassification modeled for every object, spectroscopically typed ones included.
- Make the statistical machinery automatic and correct: latent variables, mixture marginalization, label identification, selection, systematics, sampled cosmology.
- Test whether populations are distinguishable: fit models with different numbers of modes and compare them.
- Accept pre-standardization inputs from DES-SN5YR, Union3.1, SNCosmo fits, Pantheon+ and future datasets.
- Keep ArviZ as the output format so diagnostics and LOO work out of the box.
- Run a predefined analysis from a single spec file through a CLI, so a run can be reproduced and shared (§5.8). Aimed at users of the built-in components with a properly formatted data file.
- Distribute on PyPI once the package is stable, validated and useful.

**Non-goals (v1)**

- H0 and the distance ladder (calibrator SNe, Cepheid/TRGB covariance). Not planned for a long time.
- Built-in BAO and CMB likelihoods. Sazerac does not replace Cobaya.
- Exact numerical replication of UNITY1.8's parameterization choices.
- Light-curve fitting. Sazerac starts from light-curve fit outputs.

**Anti-goals (failure even if it runs)**

- A user has to write PyMC to run a standard analysis.
- A user has to understand the whole model to add one component.
- Defaults that quietly bias a scientific test (for example, priors that prevent populations from merging when the test is whether they are distinct).
- Accepting distances or covariances that were already standardized under someone else's model.
- Silent failure of the sampler: label switching, collapsed modes or divergences that are not reported.
- A run whose outputs cannot be traced to the exact spec, data, seed and software versions that produced it.

## 3. Constraints

- Python ≥ 3.12. Sazerac supports only active CPython versions (3.11 and later as of 2026-12-20), further bounded by its dependencies: current PyMC, PyTensor, nutpie, ArviZ and NumPy releases all require ≥ 3.12. PyMC for modeling and NUTS sampling; ArviZ (1.x, currently locked at 1.3: `arviz-base`, `arviz-stats`, `arviz-plots`) for results; AstroPy for tables and as the reference for distance calculations in tests.
- **Scale:** Roman, ~15,000 SNe, on a CPU cluster with GPU sometimes available. The model must be practical on CPU at that size.
- **Sampler backends:** PyMC's `pm.sample(nuts_sampler=...)` offers `"pymc"`, `"nutpie"` (compiled to Numba on CPU, or JAX), `"numpyro"` and `"blackjax"` (JAX, GPU-capable). All except `"pymc"` require a fully continuous model. Sazerac keeps the model fully continuous (no discrete latent labels), defaults to nutpie on CPU, and supports the JAX samplers when a GPU is available.
- All model math must be differentiable PyTensor expressions (NUTS needs gradients). This applies to built-in and user components.
- Inputs are pre-standardization only: light-curve fit values, per-SN covariances, host masses with errors, survey selection estimates, systematics derivatives.
- Repository rules apply: type hints define interfaces, short docstrings, design before code, pytest + ruff + mypy clean before a task is done.

## 4. Approaches considered

| Approach | Summary | Outcome |
|---|---|---|
| **A. Declarations plus a compiler** | User objects are plain declarations; a builder assembles the PyMC model from components implementing small interfaces. | **Chosen.** Mixtures need every population's log-likelihood in one place; the builder is that place. Gives inspection (`summary()`), validation, serializable model descriptions and a clean extension path. Costs more up-front design. |
| B. Components add themselves to PyMC | Current code's approach (`_add_population`, `_add_standardization`). | Rejected. Mixtures, ordering and shared/own properties cut across components, so each would need to know about the others. Hard to inspect or save. |
| C. Generate Stan code | Reuse UNITY's proven approach. | Rejected. Loses PyMC work and ArviZ tooling (LOO out of the box). |

The current `SNTheory` interface (three parallel lists) cannot express populations that tie several properties together. It is replaced, not extended. The package is early-stage, so breaking the current API is acceptable.

## 5. User-facing design

### 5.1 SNData

One internal form; loaders map each release onto it.

**Column roles.** Every column used by the model has one role:

- **Observables**: measured with error, modeled with a latent true value per SN (m_B, x1, c, or any new property such as a spectral index). The theory may standardize on any observable by name.
- **Uncertain covariates**: used to split or weight, with errors (host stellar mass).
- **Exact covariates**: redshift and survey label.
- Host properties used in the theory (host mass, sSFR) are uncertain covariates; when a population trend depends on one continuously, it gets a latent true value like an observable.
- **Type probability** (optional): a per-SN probability of being a SN Ia from a photometric classifier (DES: SuperNNova `PROB_SNNV19`). Validated to lie in [0, 1]. A value of 0 or 1 is not treated as certain (§5.2). SNe without one (for example spectroscopically typed) have no contaminant term, only the outlier term. When every value is 1 the sample is treated as spectroscopic.

Redshift column name is configurable (no hard-coded `z`).

**Measurement uncertainty.** Stored as a K×K covariance per SN over the K observables. Input may be full covariances, per-variable errors only (diagonal), or errors plus selected pairwise covariances (for example SALT's cov(x1, c)). The theory never sees which form was given.

**Survey-level information**, keyed by survey label:

- Selection estimates: median depth `m_cut` and width `σ_cut`.
- Systematics derivatives (see §5.4).

**Combining.** `data1 + data2` concatenates datasets and keeps survey labels distinct.

**Loaders.** `SNData.from_des5yr()` (reads the public release's Hubble-diagram and metadata files; works for the original release and the 2025 reanalysis), `SNData.from_union3()`, `SNData.from_pantheon_plus()`, `SNData.from_sncosmo()`, plus a generic constructor from a table and a column-role mapping. Loaders take pre-standardization quantities only. The Pantheon+ loader reads per-SN SALT values, errors, covariances and host masses, and ignores the release's final stat+sys covariance (it is post-standardization). A loader with no derivative-form systematics loads statistical uncertainties only and warns that systematics are absent.

**Validation on construction.** Required roles present; covariance matrices symmetric positive-definite; no NaNs in used columns; survey labels in the data have matching survey-level entries.

### 5.2 SNTheory

**Populations.** An `SNTheory` holds one or more `SNPopulation`s (for Banana Split: "fast" and "slow"). Each population declares only the properties where it differs from the shared defaults.

**Shared by default.** Properties set on `SNTheory` apply to every population unless a population overrides them. `summary()` prints a table of property × population, each cell marked shared or own.

**Properties a theory can declare** (each is a component, so any can be replaced by a user component):

- Latent population distribution for each observable (for example x1 ~ Normal).
- Color as a sum of latent components: an intrinsic component and a dust component (Banana Split: c = c_B + c_R, c_B ~ Normal, c_R ~ Exponential). Each component may have its own standardization slope.
- Standardization terms: per-observable or per-color-component magnitude shifts. Built-in forms in v1: linear (slope parameterized as tan(angle), following UNITY), broken linear (two slopes and a fitted or fixed break) and quadratic. Users may add other nonlinear forms (§7).
- Absolute magnitude: one population is the reference; others may declare an offset (`magnitude_offset`, build step 4).
- Host-mass step: location fitted, size at z = 0, fractional high-z asymptote, redshift decay of Rigault et al. (2013) as used in Banana Split Eq. 2.
- Unexplained dispersion: per survey, split across observables by a simplex; optional extra dispersion per population.
- **Outliers.** A broad mixture component for objects, bright or faint, that no other component describes. It is on by default and `outliers=False` removes it. It is not standardized: an uncorrelated Gaussian centered on the SN Ia mean magnitude, x1 = 0 and c = 0, with fitted widths (the UNITY form; priors from Banana Split, Table 9). Its fraction is fitted, with prior Beta(1, 99): about 1% or less is expected in a spectroscopic sample.
- **Contaminants.** Misclassified transients in a photometric sample. This component is in the model only when the theory declares it and some type probability is below 1. Each SN's weight comes from its type probability P:
  - 1 - P is limited to [0.001, 0.999] by default (`probability_limit`), because a classifier can be confidently wrong. A limit d gives every SN reported as a certain Ia a contaminant weight of about S x d, so a limit of 0.01 would compete with the outlier fraction;
  - the result is scaled by a fitted S as in BBC (Kessler & Scolnic 2017, Eqs. 6 and 7), with prior U(0, 10).

  The default distribution is DES's fitted alternative to its simulation-based one (Hlozek et al. 2012; Vincenzi et al. 2023): the contaminants use the SN Ia standardization, and the mean and scatter of their Hubble residuals are quadratic in redshift, and constant outside the fitted redshift range. The distribution, and S as a function of redshift, are replaceable without changing the builder, because contamination at z > 1 is not yet known for Roman. A replacement must be a sum of Gaussians whose parameters are smooth functions; DES's binned simulation map is not smooth enough for gradient-based sampling.

  Type probabilities that are not all 1 and not used by the theory give a `UserWarning`. Neither component carries a selection normalization of its own, since both describe observed distributions.

**Host-dependent populations.** Population parameters (latent means and widths of x1 and c, population fractions) can depend on host properties, because SN Ia light-curve parameters correlate with their hosts (Hamuy et al. 2000; Sullivan et al. 2010). Two forms:

- binned, through `VaryWith` below;
- a linear trend in a host property, such as an x1 mean linear in log host mass. Host mass is measured with error, so it is treated as an observable with a latent true value; a linear trend in a Gaussian latent keeps the marginalization analytic.

**Variation with environment.** Any parameter can be declared to vary with categorical covariates via `VaryWith(...)`: survey, redshift bin (user-supplied edges), host-mass side. Host-mass side is uncertain: each SN is weighted between low and high mass using its mass measurement and the fitted step location, marginalized like a mixture.

**Fractions.** How the population mix varies: constant, `VaryWith("z_bin", "host_mass_bin")` as in Banana Split, or a smooth function.

**Identification.** When two or more populations have the same form, the user must give `order_by` (for example `order_by="x1"`), and the builder enforces an ordering constraint on that property's population means: populations are listed in ascending order. Building fails without it. Offset priors (Banana Split's overlapping-but-shifted prior ranges) are available only as an explicit opt-out, `identified_by_priors=True`, for replicating a published analysis. This needs clear documentation and a tutorial. The documentation states that offset priors bias tests of whether modes are distinguishable, because they prevent components from merging.

**Parameter names.** Shared parameters have no suffix (`x1_mu`); a population's own ones end in its name (`x1_mu_fast`).

**Example (Banana Split nominal model):**

```python
theory = SNTheory(
    color=ColorSum(intrinsic=Normal(), dust=Exponential(vary_with=("z_bin", "host_mass_bin"))),
    intrinsic_color_slope=Linear(),                       # β_B
    dust_slope=Linear(vary_with="host_mass_bin"),          # β_R low/high
    host_mass_step=HostMassStep(location="fit", z_evolution="Rigault13"),
    dispersion=UnexplainedDispersion(vary_with="survey", split=Simplex()),
    outliers=Outliers(),                                   # the default; fitted fraction
    populations=[
        SNPopulation("fast", x1=Normal(), intrinsic_color=Normal(), x1_slope=Linear(),
                     M=Offset(), extra_dispersion=True),
        SNPopulation("slow", x1=Normal(), intrinsic_color=Normal(), x1_slope=Linear(),
                     M=Reference()),
    ],
    fractions=VaryWith("z_bin", "host_mass_bin"),
    order_by="x1",
    z_bins=[0.1, 0.5],          # edges are illustrative
)
```

Names in this example are illustrative; final names are the builder's call within the structure above.

### 5.3 Cosmology

- **μ(z) is computed inside the model**, so cosmological parameters are sampled. A model is defined by E(z; θ) and priors; Sazerac computes the distance integral numerically in PyTensor.
- **Built-in models:** flat ΛCDM, ΛCDM with curvature, wCDM, w0–wa, q0–j0 expansion, distance-modulus spline (nodes added to a flat ΛCDM Ωm = 0.3 baseline, with the degeneracy with M_B broken as in Banana Split §2.2), and fixed cosmology.
- **External constraints:** a built-in Gaussian prior on cosmological parameters (Banana Split's BAO+CMB prior on (Ωm, w0, wa)), plus an interface for arbitrary external log-likelihood terms that a user or later release supplies.
- AstroPy computes reference distances in tests and in fixed-cosmology runs.

**Core cosmologies (build step 3c).** Class and parameter names follow AstroPy where it has the parameter. None includes radiation, as in `FlatLambdaCDM`.

| Class | Sampled parameters and default priors |
| --- | --- |
| `FlatLambdaCDM` (exists) | `Om0` ~ U(0, 1) |
| `FlatwCDM` | `Om0` ~ U(0, 1), `w0` ~ U(−2, 0) |
| `Flatw0waCDM` | `Om0` ~ U(0, 1), `w0` ~ U(−10, 5), `wa` ~ U(−20, 10) |
| `LambdaCDM` | `Om0` ~ U(0, 1), `Ok0` ~ U(−1.2, 2); Ω_Λ = 1 − Ωm − Ωk |

- The `w0`, `wa` and `Ok0` ranges are the DES-SN5YR chain priors (arXiv:2401.02929, Table 3; the Ωk range is its SN-only variation). They are wide because SNe alone constrain these parameters weakly. Users override any of them with `priors=`.
- `Flatw0waCDM` does not impose w0 + wa < 0, so with wide priors it includes models whose dark energy dominates at early times. This matters when combining with CMB or BAO data; the external-constraint work in step 7 revisits it.
- Curvature enters through the transverse comoving distance (sinh for Ωk > 0, sin for Ωk < 0), with a series near Ωk = 0 so that the value and gradient are smooth through the flat case.
- Some (Ωm, Ωk) pairs have no Big Bang: E² reaches zero or below within the redshift range of the data. Those points, and points beyond the antipode of a closed universe, have zero likelihood.
- No step of the distance integral is wider than 0.25 in redshift. Without the limit a step would span the whole gap between neighboring SNe; with a sparse sample and extreme w0, wa that gives errors up to 0.02 mag (with the limit, about 1e-5 mag over the default prior ranges for the flat models, and for `LambdaCDM` away from the no-Big-Bang boundary). Very close to that boundary the `LambdaCDM` error grows, mainly at the highest-redshift SN of a small sample: at 0.01 in Ωk from the boundary it is typically below 0.002 mag, it grows closer in, and it can reach several magnitudes where an SN also lies almost at the antipode. The cause is a small integral error magnified without limit near the antipode, so there is no fixed bound. With hundreds of SNe the affected region is much smaller.

### 5.4 Systematics

Each systematic lives in the object it affects (data/telescope in `SNData`, astrophysical in `SNTheory`, cosmological in `Cosmology`) and enters in one of three forms:

1. **Continuous nuisance parameter with a prior**, marginalized in the fit. Effect is linear via supplied derivatives, or a general differentiable function.
2. **Extra dispersion**, possibly redshift-dependent.
3. **Discrete alternatives** that cannot be parameterized: separate fits, compared or combined with the model-comparison tools (§5.7). Documented per case.

Marginalizing within one fit is preferred whenever possible.

**v1 scope is the Banana Split systematics:**

- Calibration/systematics perturbations: N(0, 1) normalized nuisance parameters entering through per-SN derivatives of the observables, as supplied with the data.
- Per-survey selection (§5.9): Banana Split's form, m_cut ~ N(estimate, 0.5²) bounded to [14, 30]; σ_cut ~ N(estimate, 0.25²) bounded to [0.1, 3]; error-function selection in magnitude.
- Astrophysical choices already parameterized in §5.2 (step location and redshift decay, β_R host-mass dependence, binned fractions and dust scales, outliers, per-survey dispersion).
- Separate runs: the Banana Split model variants (third mode, β_B split by population, β_R split by population).

### 5.5 Sazerac (combiner)

`Sazerac(data, theory, cosmology)` validates the three declarations together (every property the theory uses exists as an observable or covariate; every survey has the information the theory needs), then builds the model. The three inputs and the model are read-only: changing an input means building a new `Sazerac`, so the model, `summary()` and the saved description cannot disagree.

- `build()` produces the PyMC model; `.model` exposes it.
- `sample(...)` runs NUTS and returns `InferenceData` with posterior, sample stats, per-SN pointwise log-likelihood, optional prior and posterior predictive draws, and the serialized model description.
- `summary()` shows the resolved model: components, parameters, priors, shared/own table.
- `save()` / `load()`: results as NetCDF with the model description stored alongside, enough to rebuild the model.
- `replace(...)`: a new, unsampled `Sazerac` with the named parts changed and everything else carried over; the original is unchanged. It takes `data`, `theory`, `cosmology` and `name`, plus every `SNTheory` argument as a shortcut:

  ```python
  wcdm = analysis.replace(cosmology=FlatwCDM(), name="flat_wcdm")
  broken = analysis.replace(slopes={"x1": BrokenLinear(break_point=0.0)}, name="broken")
  ```

  `SNTheory.replace(...)` does the same for a theory alone. `distributions` and `slopes` are merged by observable, so the example keeps the slope of c. `populations` is replaced as a whole. Giving `theory` together with an `SNTheory` argument is an error, as is an unknown argument. Without `name`, the original name is kept. Removing an observable needs a new `SNTheory`.
- `graph()` and `save_graph(path)`: the model graph of what is sampled, grouped by role (§5.10).
- `simulate(params)`: draw a synthetic dataset from the declared model (for posterior predictive checks and self-consistency tests).
- Plot helpers: corner plots of selected parameters; predictive-vs-observed histograms of m_B − μ(z), x1, c in redshift bins (Banana Split Fig. 1); binned Hubble residuals vs x1 and c (Figs. 2–3); per-SN population membership.

### 5.6 Posterior exploration module

A dedicated module (for example `sazerac.posterior`) for exploring sampled results, built on ArviZ 1.x so standard tooling works on the same objects:

- Corner plots of selected parameters, with sensible default groups (cosmology, standardization, populations).
- Trace plots and rank plots.
- LOO for one fit; `compare` across fits and `plot_compare`.
- Posterior predictive plots from §5.5 (binned histograms, Hubble residuals vs x1 and c, per-SN membership).
- Diagnostics summary from §5.7.

It accepts results from `Sazerac.sample()` or loaded from disk, and works without rebuilding the model.

### 5.7 Diagnostics and model comparison

Run automatically after every fit; results reported, never silently passed:

- Convergence: R̂, effective sample size, divergences.
- Label-switching check: compare the `order_by` property across chains; warn on disagreement.
- Collapse check: posterior separation between populations in units of their widths, and fraction posteriors; flag populations that look merged or empty.
- Per-SN posterior population membership probabilities stored in results.

Model comparison between fits (for example 1, 2 and 3 modes):

- **PSIS-LOO by default**, via ArviZ, using stored per-SN log-likelihoods.
- **Bayes factors** as an option, via an evidence estimate. Method (sequential Monte Carlo or bridge sampling) is the builder's call; note that PyMC's SMC does not use the external NUTS backends, so its cost at Roman scale must be measured before committing to it. Documentation notes Bayes factors' sensitivity to priors on the extra components.

### 5.8 Analysis specification and CLI

**One description, two uses.** An analysis spec is a single file that fully describes a run: data (loader, path, options), theory, cosmology, systematics, sampler settings and outputs. It is the same "model description" that `save()` stores with results (§5.5), so there is one format, not two. The Python API round-trips it: `Sazerac.from_spec(path)` builds from a file, and `to_spec(path)` writes the file for an analysis built in Python, which the CLI can then run.

**Contents.**

- `spec_version` from the first release, so the format can evolve. Unknown keys are errors, not ignored.
- Components referenced by registered name (`Normal`, `BrokenLinear`, `FlatLambdaCDM`) with optional prior overrides, mirroring the Python declarations.
- Built-in templates for predefined analyses: at least `tripp` (single population) and `banana-split` (the nominal model).

**Commands** (v1 set, see [OPEN] in §13):

- `sazerac check SPEC [--graph PATH]`: validate the spec and the data together and print `summary()`, without sampling; `--graph` also writes the model graph (§5.10).
- `sazerac run SPEC [OPTIONS]`: build, sample, run diagnostics and write the run directory (details below).
- `sazerac init TEMPLATE [PATH]`: write a template spec to edit; `sazerac init --list` lists templates (details below).
- `sazerac compare RUN ...`: LOO comparison table across runs.
- `sazerac plot RUN`: the standard posterior plots (§5.6).

**Run directory** (what makes a run reproducible and shareable):

- Results NetCDF with the spec embedded.
- The resolved spec: the input with every default filled in, so a later change to a default cannot change what an old spec meant.
- Sazerac and key dependency versions, the random seed (generated and recorded when the spec gives none), and the SHA-256 of each data file.
- The diagnostics report and a run log.
- The model graph as `model.dot`, plus `model.svg` when the Graphviz `dot` program is available (§5.10).

If a spec records a data file's SHA-256, a mismatch is an error.

**`run` overrides.** One spec can drive a quick smoke test before a full job, or the same analysis over many datasets (the SNANA bias tests):

- Sampler settings: `--draws`, `--tune`, `--chains`, `--seed`, `--sampler`.
- Data: `--data PATH` replaces the data path of a spec with one dataset; `--data NAME=PATH` replaces a named dataset in a spec with several. The SHA-256 recorded for the replaced file does not apply; the hash of the file actually used is recorded.
- Runtime only (no effect on results): `--output DIR`, `--cores`, `--overwrite`, `--strict`.
- Overrides cannot change theory, cosmology or priors; those changes are a new spec. The resolved spec records the effective values and lists every override under an `overrides` key, so the run directory alone reproduces the run.

**Exit codes.** 0 when sampling finished, with diagnostic warnings printed and recorded. With `--strict`, failed diagnostics (R̂, ESS, divergences, label switching, collapse) exit nonzero. An invalid spec, unreadable data or a crash always exits nonzero.

**`init`.** `sazerac init TEMPLATE [PATH]` writes a predefined analysis as an editable YAML spec. Every setting is written out with its default and a short comment, and the data section holds placeholders (path, column names) that `check` reports until they are filled. The templates are the specs the test suite runs and the Banana Split acceptance run uses, so they cannot drift from working code. A run directory's resolved spec is itself a valid spec, so copying it is how to rerun or vary a past run.

### 5.9 Selection

Selection is a component per survey, because real selection is more than a magnitude cut: it includes spectroscopic host-redshift efficiency (which depends on host-galaxy properties and targeting priorities) and depends on where a SN sits within the population, which its light-curve parameters show.

**Interface.** A selection component gives the detection efficiency as a function of a SN's observed quantities (m_B, x1, c, any observable), its covariates (z, host properties) and its own parameters. The builder normalizes it over each population, inside the pointwise likelihood.

**Built-in forms in v1:**

- `ErfSelection`: an error function of a linear combination of observables (m_B by default; Rubin et al. 2015 Appendix B coefficients on other observables, supplied or fitted). Its normalization over Gaussian latents is closed form.
- `TabulatedSelection`: an efficiency grid from simulations (for example SNANA runs of a survey) over z and observables, smoothly interpolated so it is differentiable. Its normalization is computed numerically with the same quadrature machinery as §6.

**Host-dependent selection.** SN Ia light-curve parameters correlate with their hosts (stretch and color with host mass, sSFR and morphology; Hamuy et al. 2000; Sullivan et al. 2010). A selection factor that depends only on a host property divides out of a SN's normalized likelihood **only if the population model is conditioned on that property** (p(x | h) rather than p(x)). Otherwise, selecting on hosts reshapes the observed distribution of SN parameters and biases the population parameters. So:

- A host-only selection factor is dropped only for host covariates the populations are conditioned on (§5.2).
- If selection depends on a host property the populations are not conditioned on, the builder refuses to drop it and says so; the user either conditions the populations on it or supplies a host-property distribution to normalize over.

### 5.10 Model graph

**Purpose.** The simplest way for a user to confirm that a spec builds the model they expect. The graph therefore shows the model that is sampled, not a hand-drawn picture of the intended one.

**What it shows.** Nodes and edges come from PyMC's own graph of `Sazerac.model` (`pymc.model_graph`), so every sampled parameter, deterministic, data node and the likelihood node appear exactly as built, with their prior families, dims and the `sn` plate; the prior values are in `summary()`. Sazerac adds labeled boxes that group nodes by role, using the builder's record of which component created each parameter:

- Cosmology (`Om0`, and later w0, wa and the like).
- Intrinsic SN (`M_B`, `sigma_int`).
- For each observable: its population (`x1_mu`, `x1_sigma`) and its standardization (`x1_slope`, or `x1_slope_low`, `x1_slope_high`, `x1_break_point`), with angle parameters inside the box of the slope they define.
- Data and likelihood (`observations`, `obs`).

Later build steps add their own boxes: one per population, outliers and contaminants (step 4), environment terms (step 5), selection and systematics nuisances (step 6). Each such step adds a test that its parameters land in the right box.

**Interface.** `Sazerac.graph(**kwargs)` returns a `graphviz.Digraph`, which displays inline in Jupyter; its keyword arguments are `var_names` and `graph_attr`. `Sazerac.save_graph(path)` chooses the format from the extension. `.dot` needs only the Python package; `.svg`, `.pdf` and `.png` need the Graphviz `dot` program, and a missing `dot` raises an error that names how to install it. Building the graph never samples.

**What the graph cannot show.** Latent true values (x1, c) and μ(z) are not nodes, because the builder marginalizes the latents inside the likelihood (§6). The documentation says so and points to `summary()` for the full declaration.

**Preconditions in the builder.**

- `obs` gets a sampling function that draws from the declared generative model (latents from their populations, standardization shifts, intrinsic scatter, measurement noise). PyMC needs it to evaluate shapes for the graph, and it also provides prior and posterior predictive draws (§5.5), part of what `simulate()` needs. Draws are the marginal of m_B, not conditioned on the observed x1 and c, so they test the population distribution of m_B but must not be paired with the observed x1 or c; joint draws of every observable come from `simulate()`. Steps that change the observed distribution (contaminants in step 4, selection in step 6) must update the sampling function to match the likelihood.
- The `observations` data node feeds `obs` as an input, so the data's connection to the likelihood is visible.

**Deferred.** Named intermediate quantities (per-SN μ(z) + M_B, per-observable magnitude shifts) as Deterministics would show the process more directly, but each stores n_sn values per draw. Revisit after seeing the grouped graph on real models.

## 6. Statistical machinery the builder guarantees

- **Analytic marginalization of per-SN latent true values.** No per-SN parameters are sampled (at 15,000 SNe that would be ≥45,000 extra parameters). For each SN and each mixture component, the latent true values are integrated out in closed form:
  - Gaussian latents (x1, intrinsic color) convolved with the Gaussian measurement covariance give a multivariate normal.
  - The exponential dust latent (c_R ≥ 0, entering m_B and c linearly) is integrated exactly: after completing the square it is a one-sided Gaussian integral, giving a closed form in the log normal CDF. **Exact exponential dust, not a Gaussian-mixture approximation.** Implementations must use numerically stable log-CDF functions and be tested against numerical quadrature, including tails.
- Measurement covariance: per-SN K×K covariance plus unexplained dispersion.
- Mixture marginalization over type (Ia, outlier or contaminant), populations and host-mass side, with discrete labels summed out analytically (log-sum-exp).
- **Hybrid marginalization for standardizations.** Each standardization either supplies a closed-form marginal or is integrated numerically; either way no per-SN parameters are sampled and the pointwise log-likelihood stays marginal.
  - Linear: closed form (part of the multivariate normal above).
  - Broken linear on a Gaussian latent: closed form. The integral over the latent splits at the break into two truncated-Gaussian terms, each a multivariate normal density times a normal CDF, combined with log-sum-exp in log space.
  - Quadratic and user-defined nonlinear shifts: per-SN Gauss–Hermite quadrature over that latent, centred and scaled on the latent's conditional distribution given the SN's measurements. Latents with linear standardizations stay analytic.
  - Two nonlinear latents on one SN use a tensor-product grid; cost is tracked by the benchmark.
  - A standardization declares its kinks (points where the shift is not smooth, such as a broken-linear break). Quadrature splits the latent's range at each kink and integrates every piece with its own Gauss rule, so a kinked latent integrated numerically (for example a second broken-linear one) keeps full accuracy. When a closed-form broken-linear latent is also present, the kinked latent's target is a mixture over the two sides of that break, so each piece is covered for both sides. This is accurate but comparatively slow (about 40x a single broken-linear model), and the builder warns about it.
  - A nonlinear standardization of a color component that also carries exponential dust needs quadrature over the dust latent as well (scheme is the builder's call).
  - Accuracy: every quadrature path is tested against a high-order reference, including tails; `check_component` runs the same test for user components. Node counts are the builder's call, chosen by those tests.
  - The selection normalization uses the same machinery.
- **Population components must declare an analytically marginalizable form:** Gaussian, mixture of Gaussians, or one-sided exponential, with at most one exponential latent per SN per mixture component. Other distributions need sampled latents with post-hoc integration; that path is out of scope for v1 (a user can instead supply a Gaussian-mixture approximation).
- Benchmark: a synthetic Banana-Split-like model with 15,000 SNe, timed on CPU with nutpie, tracked from the first end-to-end model onward.
- Ordering constraint for identification.
- Selection effects (§5.9): a selection component per survey. The selection normalization is integrated over the full mixture (SN Ia populations × host-mass side, with binned fractions; outliers and contaminants are excluded, §5.2) and is included in each SN's pointwise log-likelihood. *(Builder-check call.)*
- Pointwise log-likelihood for LOO and Bayes factors is **marginal over each SN's latent true values**: log ∫ p(obs_i | true) p(true | populations) d(true), with selection included. It falls directly out of the hybrid marginalization above. (A term conditional on latents would not see the population mixture and could not compare numbers of modes.) The selection normalization for `ErfSelection` with exponential dust is also closed form (a one-sided integral of a normal CDF against an exponential); other selection forms use quadrature.
- Sampled cosmology via numerical integration of 1/E(z).
- Nuisance parameters for systematics via supplied derivatives.

## 7. Extension interfaces

Built-in components are implemented through the same public interfaces, so user components get identical treatment. A component declares parameters with default priors (overridable per instance) and provides math as PyTensor expressions. The builder handles names, dimensions, sharing, mixtures, ordering, prior registration and serialization.

| Extension point | Author provides |
|---|---|
| Population distribution | `params`, its marginalizable form (Gaussian, Gaussian mixture, or one-sided exponential, from which the builder derives the convolution), `draw(rng, size, **params)` |
| Standardization | `params`, `magnitude_shift(true_value, **params)`; optionally a closed-form marginal, otherwise the builder integrates numerically (§6) |
| Cosmology | `params`, and `E(z, **params)` or `distmod(z, **params)` |
| Systematic | `params`, effect on observables |
| Selection | `params`, `efficiency(observed, covariates, **params)`; optionally a closed-form normalization, otherwise the builder integrates numerically |
| Data loader | function returning core `SNData` |
| External likelihood term | `params` used, `logp(**params)` |

`sazerac.check_component(obj)` validates a component before use: correct shapes, finite `logp` with gradients, and recovery of its own parameters from data made with `draw`.

Every component has a registered name and serializable parameters, so it can appear in a spec (§5.8). A user component is registered on import.

Escape hatch: after `build()`, `.model` exposes the PyMC model for direct edits, documented as unsupported.

## 8. Validation and acceptance

- **Unit tests** per component and per data loader.
- **Distances**: built-in cosmologies match AstroPy distance moduli to a tight tolerance over 0.01 < z < 2.5, including for a single SN at z = 2.5 and across the default prior ranges; curved ΛCDM matches flat ΛCDM at Ωk = 0 with a finite gradient. Curved distances are checked against direct numerical integration, and against AstroPy only for ΩΛ ≥ 0: AstroPy 8.0.1's `LambdaCDM` returns NaN or wrong distances for ΩΛ < 0, which the default `Ok0` prior allows.
- **Self-consistency**: `simulate` then fit recovers parameters (pulls consistent with unit width) for a small two-population model.
- **Independent-simulation bias test**: many SNANA realizations (realistic selection, true exponential dust, known truth) run through Sazerac; report bias and pulls per parameter. Banana Split's lesson: testing on self-simulated data is too easy.
- **DES-SN5YR acceptance** (first): on the public DES-SN5YR data, flat ΛCDM SN-only Ω_M consistent with the published 0.352 ± 0.017 within uncertainties, with classification handled by the contaminant component. The same spec runs on the 2025 reanalysis data.
- **Banana Split acceptance**: on Union3.1, the nominal model gives standardization and cosmology results consistent with the published values within uncertainties (for example flat ΛCDM SN-only Ωm = 0.334 +0.025/−0.024; α_fast ≈ 0.242, α_slow ≈ 0.169; δ(z = 0) consistent with zero).
- **Mode-collapse test**: a 2-population model fit to 1-population simulated data reports collapse, and LOO does not prefer it.

## 9. Tooling (precondition)

Before model work: ruff and mypy in the dev dependencies with explicit `[tool.ruff]` and `[tool.mypy]` configuration; `[tool.pytest.ini_options]` with `testpaths`; existing ruff and mypy findings fixed; one make target running all three. Packaging is set up early so a later PyPI release is routine: complete `pyproject.toml` metadata (SPDX license expression, classifiers, URLs, author without email), lower-bound dependency ranges (exact pins only in `uv.lock`), the `graphviz` Python package as a core dependency for the model graph (§5.10; the `dot` program is a documented system requirement), a `py.typed` marker, a single-sourced version, `CITATION.cff` (with ORCID), `CHANGELOG.md` updated by every PR, and CI that runs the checks and test-installs the built wheel. The release workflow (tag-triggered, PyPI trusted publishing) is added at the first release. This is build step 1.

## 10. Build order

Each step gets an implementation plan in `.claude/plans/`; a step is done when its plan's PRs merge. Progress lives in the plans' checkboxes, not here.

1. **Tooling and packaging (§9).** Ruff, mypy, pytest config, `make check`, API reference docs, README, packaging metadata, CI. Plan: `.claude/plans/2026-12-19-plan1-foundation.md`.
2. **Core interfaces.** Prior declarations; Population, Standardization and Cosmology interfaces; component registry and spec round-trip for priors and components; `SNData` core form (observables, per-SN covariance: full, diagonal or pairwise; validation) and generic constructor. Plan: plan 1.
3. **Single population end to end.** `SNTheory` with shared-by-default properties and `summary()`; sampled flat ΛCDM with in-graph distance modulus matching AstroPy; builder with marginalized latents; linear, broken-linear and quadratic standardizations; `Sazerac` build, sample (nutpie) and convergence diagnostics; 15,000-SN CPU benchmark. Plan: plan 1.
3b. **Model graph.** `obs` sampling function and the `observations` input (§5.10); `graph()` and `save_graph()` with role boxes for the step-3 components; tests that a known spec produces the expected nodes, edges and boxes. Plan: plan 2.
3c. **Variants and core cosmologies.** Two pull requests: `replace()` on `SNTheory` and `Sazerac` (§5.5); then `FlatwCDM`, `Flatw0waCDM` and `LambdaCDM` with the integration-step limit (§5.3), parameter-recovery tests, and the usage guide's list of cosmologies extended. Plan: `.claude/plans/2026-12-21-plan3-variants-cosmologies.md`.
4. **Mixtures and contaminants.** Multiple populations with shared/own resolution and per-population parameter names; Gaussian-mixture forms; log-sum-exp over populations and type; per-population magnitude offsets; outliers with a fitted fraction; contaminants weighted by calibrated type probabilities; `order_by` ordering (build fails without it for same-form populations); offset-prior opt-out; label-switching and collapse diagnostics; per-SN membership and type probabilities; LOO comparison; a tutorial on populations and `identified_by_priors`. Five pull requests. Plan: `.claude/plans/2026-12-22-plan4-mixtures-contaminants.md`.
5. **Environment.** Host-dependent populations (binned and linear trends in host properties, host mass as a latent); `VaryWith` (survey, redshift bins, host-mass side); host-mass step with fitted location, uncertain mass side marginalized, Rigault et al. (2013) redshift decay; per-survey dispersion with simplex split; extra per-population dispersion.
6. **Selection and systematics.** Selection component interface; host-dependent selection rules (§5.9); `ErfSelection` (closed form) and `TabulatedSelection` (numerical); normalization over the full mixture inside the pointwise likelihood; systematics nuisance parameters from supplied derivatives.
7. **Other cosmologies and external terms.** q0–j0, distance-modulus spline; Gaussian prior on cosmological parameters; external likelihood-term interface.
8. **DES-SN5YR end to end.** DES-SN5YR and SNANA simulation loaders; `data1 + data2`; `save()`/`load()`; analysis spec files, templates and the CLI (§5.8); posterior exploration module (corner, trace, rank, LOO, `compare`, `plot_compare`, predictive plots); `simulate()`; SNANA bias tests on DES-like simulations; DES-SN5YR acceptance; narrative usage docs with DES as the first tutorial; contaminant models from simulations, first as priors on the quadratic form and, if that is too simple, as a Gaussian mixture fitted to the simulation; skills for version bumps and releases.
9. **Color and Banana Split.** Color as intrinsic plus dust with separate slopes; exact exponential dust marginalization tested against quadrature; Union3.1 loader; Banana Split acceptance with published offset priors and with neutral `order_by` defaults; mode-collapse test; Banana Split tutorial.
10. **Remaining loaders and validation.** SNCosmo (x0 → m_B) and Pantheon+ (statistical only, with warning) loaders; remaining §8 validation.
11. **Bayes factors and extensions.** Evidence estimate (measure SMC cost at Roman scale first); `check_component`; extension documentation.

## 11. Defaults chosen

- Shared-by-default properties with per-population overrides.
- (rev. 4) `replace()` keeps the original name when none is given.
- (rev. 4) Zero likelihood, not an error, for sampled cosmologies with no Big Bang.
- `order_by` required when populations share form; building fails without it.
- Loaders without derivative-form systematics load statistical uncertainties only, with a warning.
- Standardization slopes parameterized as tan(angle), as in UNITY.
- Selection modeled as an error function in magnitude per survey.
- Results format: ArviZ `InferenceData` in NetCDF, with the model description stored alongside.
- Extension math written in PyTensor.
- Raw PyMC model exposed as an unsupported escape hatch.
- Model graph built from PyMC's graph of the sampled model, grouped into role boxes by Sazerac; `graphviz` is a core dependency.
- CLI built with click (already a dependency; `sphinx-click` documents it).
- Resolved spec always written to the run directory; a seed is generated and recorded when none is given.
- The current `SNTheory`/`Sazerac` API is replaced.
- Default prior on population fractions: uniform (Dirichlet with all concentrations 1); documented, since it influences whether an extra mode empties or merges. *(Builder-check call.)*
- Pantheon+ and other releases without derivative systematics load statistical uncertainties only, with a warning (confirmed in discussion).
- No Cobaya integration in v1 in either direction; external constraints enter through §5.3's interface. *(Builder-check call.)*

## 12. Left to the builder

- Final class and argument names within the structure of §5, except those §5.3 and §5.5 fix.
- Internal representation between declarations and the PyMC model.
- Numerical integration scheme for distances (must meet the AstroPy tolerance test).
- Quadrature node counts and the dust-latent quadrature scheme (must meet the accuracy tests in §6).
- Evidence estimation method for Bayes factors.
- Plot styling.

## 13. Open

- Resolved (rev. 5): outliers and contaminants are separate components. Outliers are on by default; contaminants need type probabilities.
- Resolved (rev. 5): type probabilities are limited to 0.001-0.999 by default, chosen from simulated fits recorded in plan 4.
- For step 8 and Roman: whether S needs to vary with redshift at z > 1.
- Resolved (rev. 4): curved ΛCDM samples `Ok0`, not `Ode0`; 0 means flat, and DES quotes it.
- Resolved (rev. 4): `replace(distributions={...})` and `replace(slopes={...})` merge by observable.
- Resolved (rev. 4): default `w0`, `wa` and `Ok0` priors are the wide DES-SN5YR ranges, not DESI's narrower ones, which would exclude the DES SN-only `wa`.
- For step 8: one `analysis.yaml` should be able to list several cosmologies sharing one data and theory section; to be designed with §5.8.
- Resolved (rev. 3): `graphviz` is a core dependency, since the graph is a routine check.
- Resolved (rev. 3): when `dot` is missing, `sazerac run` writes `model.dot` and warns; it does not fail.
- Resolved (rev. 2): spec files are YAML (adds PyYAML).
- Resolved (rev. 2): specs may reference user components by import path (`mypkg.dust:MyDust`); `check` lists every non-built-in component a spec will import.
- Resolved (rev. 2): v1 commands are `check`, `run`, `init`, `compare` and `plot`.
- Resolved (rev. 2): `run` refuses an existing run directory unless `--overwrite` is given.
- Resolved (rev. 2): Python floor lowered to 3.12, the oldest version all dependencies support; CI tests 3.12 to 3.14.
- Resolved (rev. 2): Python API names are `Sazerac.from_spec(source)` (path or dict) and `to_spec(path=None)` (returns the dict, writes when given a path). `save()`/`load()` remain for results.
- Resolved (rev. 2): DES-SN5YR is the first acceptance target, Banana Split second. One non-Ia component serves outliers and contaminants, with a fitted fraction or a calibrated type probability per SN (superseded in rev. 5); spectroscopically typed SNe can be misclassified too. The type-probability calibration (S_CC) is fitted by default.
- Resolved (rev. 2): selection is a component (§5.9), because real selection includes host-redshift efficiency and population-dependent terms. Host-only selection factors cancel only for host properties the populations are conditioned on, since SN parameters correlate with hosts.
- Resolved (rev. 2): `run` accepts overrides of sampler settings and data paths (§5.8), recorded in the resolved spec; `--strict` makes failed diagnostics exit nonzero.
Resolved:


- Resolved: analytic marginalization with exact exponential dust; nutpie default on CPU, JAX samplers for GPU.
- Resolved: all Union3.1 inputs are available to the user (per-SN covariances, host masses, selection estimates, systematics derivatives). SNCosmo loader (my call): reads a table of SNCosmo SALT fit results (x0, x1, c with their covariance) and converts x0 to m_B with error propagation; adjust when a concrete file format is chosen.
- Resolved: the acceptance run uses both the published offset priors (like-for-like with the paper) and neutral defaults with `order_by`. The offset-prior opt-out is built with mixtures (build step 4).
- Resolved: independent simulations come from SNANA, which the user can run at scale for bias testing. Sazerac needs a loader for SNANA simulation outputs; it does not include its own independent simulator.
- Resolved: scale target is Roman, ~15,000 SNe, on a CPU cluster with GPU sometimes available. Speed is a design requirement: the model must be practical on CPU at that size; GPU is an optional accelerator.
