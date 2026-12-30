# Usage

Sazerac is pre-alpha. A CLI reference will follow with the loaders, spec files and CLI.

## Fitting several cosmologies

The usual analysis keeps the data and the SN theory the same and fits several cosmological models. Declare the data and the theory once. This example uses three made-up supernovae:

```python
from astropy.cosmology import Planck18
from sazerac import (
    Fixed,
    FlatLambdaCDM,
    Flatw0waCDM,
    FlatwCDM,
    LambdaCDM,
    Sazerac,
    SNData,
    SNTheory,
    populations,
    priors,
)
from sazerac.standardizations import Linear

data = SNData.from_table(
    {
        "z": [0.1, 0.4, 0.8],
        "m_B": [19.3, 22.6, 24.4],
        "x1": [0.2, -0.5, 0.9],
        "c": [0.01, -0.03, 0.05],
        "m_B_err": [0.1, 0.1, 0.1],
        "x1_err": [0.3, 0.3, 0.3],
        "c_err": [0.03, 0.03, 0.03],
    },
    observables=["m_B", "x1", "c"],
    errors={"m_B": "m_B_err", "x1": "x1_err", "c": "c_err"},
)
theory = SNTheory(
    distributions={"x1": populations.Normal(), "c": populations.Normal()},
    slopes={"x1": Linear(), "c": Linear()},
)
```

Then list the cosmologies:

```python
cosmologies = {
    "flat_lcdm": FlatLambdaCDM(),
    "flat_wcdm": FlatwCDM(),
    "flat_w0wacdm": Flatw0waCDM(),
    "lcdm": LambdaCDM(),
    "planck18": Fixed(Planck18),
}
```

These are the available cosmologies and the default priors of the parameters they sample:

| Class | Model | Default priors |
|---|---|---|
| `FlatLambdaCDM` | Flat ΛCDM | `Om0` uniform from 0 to 1 |
| `FlatwCDM` | Flat, constant w | `Om0` as above; `w0` uniform from -2 to 0 |
| `Flatw0waCDM` | Flat, w(a) = w0 + wa (1 - a) | `Om0` as above; `w0` uniform from -10 to 5; `wa` uniform from -20 to 10 |
| `LambdaCDM` | ΛCDM with curvature, ΩΛ = 1 - Ωm - Ωk | `Om0` as above; `Ok0` uniform from -1.2 to 2 |
| `Fixed` | Any AstroPy cosmology, held fixed | None |

The ranges for `w0`, `wa` and `Ok0` follow the [DES-SN5YR analysis](https://arxiv.org/abs/2401.02929) (Table 3). They are wide on purpose: supernovae alone constrain `w0` and `wa` only weakly, so a narrow prior could decide the answer. To change a prior or add an outside constraint, use `priors=`. The other parameters keep their defaults:

```python
cosmologies["flat_wcdm_om_prior"] = FlatwCDM(
    priors={"Om0": priors.Normal(0.31, 0.01)}
)
```

Build one analysis for each cosmology:

```python
analyses = {
    name: Sazerac(data, theory, cosmology, name=name)
    for name, cosmology in cosmologies.items()
}
```

Sample them all, then compare how well they predict the data:

```python
import arviz as az

results = {name: a.sample(random_seed=1) for name, a in analyses.items()}
print(az.compare(results, var_name="obs"))
```

The comparison is fair because every analysis has the same data and SN theory. It uses leave-one-out cross-validation (LOO).

Three supernovae are too few for a real fit, so this example gives warnings: Sazerac reports poor convergence and ArviZ reports unreliable LOO values. Do not ignore either one with real data.

`Flatw0waCDM` is the hardest to sample, because its posterior has a long tail. If it gives a convergence warning, use more draws and smaller steps, for example `sample(draws=3000, target_accept=0.95)`, and check the warning again.

### Curved models

Some combinations of `Om0` and `Ok0` are impossible for your data: the universe has no Big Bang within the redshift range of the supernovae, or a supernova lies at or beyond the antipode (the far side) of a closed universe. Sazerac gives them zero likelihood, so they are never part of the result.

Distances are less accurate very close to the no-Big-Bang boundary, mainly for the highest-redshift supernova in a small sample. When `Ok0` is 0.01 from the boundary the error is typically below 0.002 mag. It grows closer in, and can reach several magnitudes where a supernova also lies almost at the antipode. With hundreds of supernovae the affected region is much smaller. If your posterior reaches the boundary, sampling may also report divergences, which triggers the convergence warning.

AstroPy 8.0.x returns NaN or wrong distances for its own `LambdaCDM` when ΩΛ is negative. This affects `Fixed(...)` around such a cosmology and the AstroPy object from `LambdaCDM().astropy(...)`, but not a sampled `LambdaCDM`.

## Checking the model graph

You can draw a model before sampling it. This continues the example above:

```python
analysis = analyses["flat_lcdm"]
graph = analysis.graph()  # a graphviz.Digraph, shown inline in Jupyter
analysis.save_graph("model.dot")
print(analysis.summary())
```

The graph shows:

- each sampled parameter with the type of its prior (`summary()` gives the prior values), and the arrows between variables;
- a slope with a `TanAngle` prior as two nodes, the sampled angle and the slope computed from it;
- the data and likelihood nodes inside PyMC's plates, labeled with their dimensions;
- a box for each role: intrinsic SN, cosmology, and each observable's population and standardization;
- an "Outliers" box for the outlier component, and a "Contaminants" box if the model has contaminants;
- with several populations, a box for each population's own parameters and a "Populations" box for the fractions and the ordered means.

It does not show the latent true values, which are marginalized out of the likelihood, or the distance modulus μ(z), which is computed inside it. Fixed values are not parameters, so they do not appear either:

- a `Fixed` cosmology and its parameter values are on the `cosmology:` line of `summary()`;
- a fixed `BrokenLinear` break point is under `components:` in `summary()`, marked `(fixed)`.

`save_graph(path)` picks the format from the file extension: `.dot` or `.gv` (DOT source), `.svg`, `.pdf` or `.png`. It also takes the options of `graph()`, `var_names` and `graph_attr`.

Writing `.svg`, `.pdf` or `.png` (and showing the graph in Jupyter) needs the Graphviz `dot` program, which `uv` and `pip` do not install. Install it with one of:

```bash
brew install graphviz
conda install -c conda-forge graphviz
apt install graphviz
```

`.dot` and `.gv` files can be written without it.

## Building a variant of an analysis

A `Sazerac` object cannot be changed after it is built, so its model, `summary()` and saved description always agree. To try something different, use `replace()`. It returns a new, unsampled analysis with the parts you name changed and everything else carried over, and leaves the original as it was.

**A different cosmology.** The data and the theory are reused as they are:

```python
planck = analysis.replace(cosmology=Fixed(Planck18), name="planck")
```

**A different SN theory.** `replace()` also takes any argument of `SNTheory`. This gives x1 a broken-linear standardization:

```python
from sazerac.standardizations import BrokenLinear

broken = analysis.replace(
    slopes={"x1": BrokenLinear(break_point=0.0)}, name="broken"
)
print(broken.summary())
```

`slopes` and `distributions` are merged by observable, so c keeps its standardization. `populations`, `outliers` and `contaminants` are replaced as a whole. Everything you do not replace carries over, including priors you customized. Without `name`, the new analysis keeps the original name.

To fit the new theory with every cosmology, use it in the loop above:

```python
broken_analyses = {
    name: broken.replace(cosmology=cosmology, name=f"broken_{name}")
    for name, cosmology in cosmologies.items()
}
```

You can also pass a whole new theory as `theory=`, but not together with `SNTheory` arguments. To remove an observable, build a new `SNTheory`. `SNTheory.replace()` works the same way on a theory alone.

## Several populations

A theory can hold several SN Ia populations. Each `SNPopulation` declares only what differs from the rest of the theory, and everything else is shared. Here "fast" and "slow" supernovae have their own x1 distributions, but share the color distribution and both slopes:

```python
from sazerac import SNPopulation

two = SNTheory(
    distributions={"c": populations.Normal()},
    slopes={"x1": Linear(), "c": Linear()},
    populations=[
        SNPopulation("fast", distributions={"x1": populations.Normal()}),
        SNPopulation("slow", distributions={"x1": populations.Normal()}),
    ],
    order_by="x1",
)
mixture = analysis.replace(theory=two, name="two_populations")
print(mixture.summary())
```

- **Parameter names.** A shared parameter has no suffix (`x1_slope`). A population's own parameters end in its name (`x1_mu_fast`). A population name must therefore be a valid Python name; `outlier` and `contaminant` are reserved.
- **Fractions.** The vector `fraction` holds the fraction of supernovae in each population. Its prior is `priors.Dirichlet(1.0)`, which favors no particular mix. Change it with `fractions=`.
- **Magnitudes.** All populations have the same absolute magnitude `M_B` by default. To let one differ, give it a prior on its offset, such as `magnitude_offset=priors.Normal(0.0, 0.1)`. This adds the parameter `M_B_offset_fast`. At least one population must have no offset, because `M_B` describes it.
- **Membership.** No supernova is assigned to a population. The likelihood of each one is summed over the populations, weighted by their fractions.

To go back to one population, declare the shared x1 distribution and remove the populations. `order_by` is then ignored:

```python
one = mixture.replace(
    distributions={"x1": populations.Normal()}, populations=(), name="one_population"
)
```

### Keeping populations apart

Two populations have the same form when they use the same distribution class for every observable. Nothing in such a model says which one is "fast" and which is "slow": swapping the labels, with all of their parameters, gives the same likelihood. Different slope classes do not prevent this, because `BrokenLinear` with two equal slopes is `Linear`. The sampler can then swap the labels between chains or in the middle of one, and `x1_mu_fast` becomes a blend of both populations with no useful meaning. Sazerac therefore does not build such a model until you say what keeps the populations apart. There are two ways.

**`order_by="x1"` is the normal choice.** List the populations in ascending order of their mean x1, as in the example above. The means are then sampled so that `x1_mu_fast < x1_mu_slow` always holds. It works for any observable in which every population has its own distribution with a `Normal` prior on the mean. If your populations differ only in another property, such as a slope, give each its own x1 distribution as well or use the second way.

The ordered means are sampled together as one vector, `x1_mu_ordered`, which also appears in the results. Each mean keeps the prior you declared, restricted to the ordered region.

**`identified_by_priors=True` is for priors that already separate the populations.** Use it to repeat a published analysis that kept its populations apart this way:

```python
separated = SNTheory(
    distributions={"c": populations.Normal()},
    slopes={"x1": Linear(), "c": Linear()},
    populations=[
        SNPopulation(
            "fast",
            distributions={
                "x1": populations.Normal(
                    priors={"mu": priors.TruncatedNormal(-1.0, 0.5, -3.0, 0.0)}
                )
            },
        ),
        SNPopulation(
            "slow",
            distributions={
                "x1": populations.Normal(
                    priors={"mu": priors.TruncatedNormal(0.5, 0.5, -0.5, 2.0)}
                )
            },
        ),
    ],
    identified_by_priors=True,
)
```

Sazerac does not check that your priors are enough. If they overlap too much, the labels can still swap. Chains that settled on different labels disagree, so R-hat is high and Sazerac gives a convergence warning. If every chain swaps often, there may be no warning, and the two populations have nearly equal, blended posteriors.

**Do not use either fit alone to decide whether there are two populations.** Priors that keep populations apart bias that test: they stop the two from merging, so they look distinct even when the data has only one population. An ordering has a weaker form of the same effect, because the difference between the means can never be zero or negative.

### A population that is not one Gaussian

A population's distribution can be a sum of Gaussians. Nothing is sampled per supernova: each Gaussian term is marginalized like a single Gaussian. Sazerac has no built-in class for this, so write one. `form` returns a `GaussianMixtureForm`, and `draw` must draw from that same distribution:

```python
import numpy as np
from sazerac.populations import GaussianMixtureForm, Population


class TwoPeaks(Population):
    params = {
        "mu": priors.Normal(0.0, 1.0),
        "gap": priors.HalfNormal(1.0),
        "sigma": priors.HalfNormal(1.0),
    }

    def form(self, **params):
        return GaussianMixtureForm(
            weights=[0.3, 0.7],
            means=[params["mu"], params["mu"] + params["gap"]],
            sigmas=[params["sigma"], params["sigma"]],
        )

    def draw(self, rng, size, **params):
        upper = rng.random(size) >= 0.3
        return rng.normal(params["mu"] + upper * params["gap"], params["sigma"], size)


peaks = theory.replace(
    distributions={"x1": TwoPeaks(), "c": populations.Normal()}
)
```

- **Weights** must be positive and sum to 1. Sazerac checks this only when all of them are plain numbers. If a weight is a sampled parameter, your `form` must guarantee it, for example `[w, 1 - w]` with a uniform prior on `w` from 0 to 1.
- **Cost** grows as the product of the term counts. Two terms for x1 and three for c are six likelihood evaluations per supernova, for each population that uses both.
- **Ordering.** `order_by` needs a class attribute `location` that names the parameter to order. A mixture has none unless you set it. In `TwoPeaks`, `location = "mu"` would order the lower peaks, not the population means.
- **Keeping populations apart.** Sazerac asks for `order_by` or `identified_by_priors` only when populations use the same distribution classes. A population that is a sum of Gaussians with free weights, means and widths can still trade a Gaussian with a `Normal` population beside it, and the fit builds without an error. Constrain the terms, as `TwoPeaks` does, or use priors that keep them apart.

## Outliers

Every model has an outlier component unless you remove it. It describes the few objects, too bright or too faint, that no SN Ia population explains, so that they do not bias the other parameters. Each supernova's likelihood is a weighted sum: 1 - f times the SN Ia part, plus f times the outlier part, where f is the fitted `outlier_fraction`. No supernova is labeled or removed.

The outlier part is one broad Gaussian. Its center is fixed at the mean SN Ia magnitude, μ(z) + `M_B`, with x1 = 0 and c = 0; only its widths are fitted. It has no standardization and no correlation between observables beyond the measurement covariance. The magnitude width replaces the intrinsic dispersion `sigma_int`. These are its parameters:

| Parameter | Meaning | Default prior |
|---|---|---|
| `outlier_fraction` | Fraction of objects that are outliers | `Beta(1, 99)` |
| `outlier_sigma` | Width (standard deviation) in magnitude | `TruncatedNormal(0.5, 0.5, 0.2, 2)` |
| `outlier_x1_sigma` | Width in x1 | `TruncatedNormal(3, 3, 1, 10)` |
| `outlier_c_sigma` | Width in c | `TruncatedNormal(0.5, 0.5, 0.1, 1)` |

The last three are priors on widths, which must be positive, so they are not centered on zero. They come from the Banana Split analysis ([arXiv:2601.19854](https://arxiv.org/abs/2601.19854), Table 9). Their lower limits keep the outlier part broad. Without a lower limit, a width could shrink until the outlier part describes ordinary SNe Ia, and `outlier_fraction` would lose its meaning.

The fixed center treats outliers as equally likely to be too bright or too faint. That suits a sample with little contamination. Core-collapse supernovae are mostly fainter than SNe Ia, so for a photometric sample add [contaminants](#spectroscopic-and-photometric-samples), which describe them separately.

The prior on the fraction has a mean of 1% and puts about 95% of its weight below 3%. This suits a sample of spectroscopically confirmed supernovae. For a sample with more outliers, change it with `priors=`. The width in magnitude is changed the same way, and the widths in the other observables with `widths=`:

```python
from sazerac import Outliers

more_outliers = analysis.replace(
    outliers=Outliers(
        priors={
            "fraction": priors.Beta(1, 19),
            "sigma": priors.TruncatedNormal(1.0, 1.0, 0.2, 3.0),
        },
        widths={"x1": priors.TruncatedNormal(2.0, 1.0, 0.5, 5.0)},
    ),
    name="more_outliers",
)
```

Widths you do not give keep their defaults. Only x1 and c have one, so a theory with another observable needs a width for it. Sazerac raises an error that names the observable. The prior on the fraction must be a `Beta`, or a `Uniform` or `TruncatedNormal` with both bounds between 0 and 1.

To fit without outliers, use `outliers=False`:

```python
no_outliers = analysis.replace(outliers=False, name="no_outliers")
```

The populations' `fraction` still sums to 1: it describes the supernovae that are not outliers.

## Spectroscopic and photometric samples

In a photometric sample, a classifier decides which objects are SNe Ia, and some of them are not. Give `SNData` the column with each object's probability of being a SN Ia, and give the theory a contaminant component. This example uses twelve made-up supernovae:

```python
from sazerac import PolynomialContaminants

nan = float("nan")
photometric = SNData.from_table(
    {
        "z": [0.05, 0.08, 0.2, 0.3, 0.35, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9],
        "m_B": [17.5, 18.6, 20.9, 21.8, 23.4, 22.6, 23.2, 23.4, 25.0, 24.1, 24.4, 24.8],
        "x1": [0.2, -0.5, 0.9, 0.1, -1.4, 0.3, -0.2, 0.8, -0.9, 0.4, 0.0, 0.6],
        "c": [0.01, -0.03, 0.05, 0.0, 0.2, -0.05, 0.02, 0.04, 0.15, 0.0, -0.02, 0.03],
        "m_B_err": [0.1] * 12,
        "x1_err": [0.3] * 12,
        "c_err": [0.03] * 12,
        "prob_ia": [nan, nan, 1.0, 0.98, 0.1, 1.0, 0.9, 1.0, 0.0, 0.7, 1.0, 0.95],
    },
    observables=["m_B", "x1", "c"],
    errors={"m_B": "m_B_err", "x1": "x1_err", "c": "c_err"},
    type_probability="prob_ia",
)
contaminated = analysis.replace(
    data=photometric,
    contaminants=PolynomialContaminants(),
    name="photometric",
)
print(contaminated.summary())
```

The data decides whether the contaminants are in the model, so the same theory works for both kinds of sample:

| Type probabilities | Components in the model |
|---|---|
| No column, or all blank | Populations and outliers. Sazerac warns if the theory has contaminants. |
| All 1 (blanks allowed) | Populations and outliers. |
| Some below 1 | Populations, outliers and contaminants. Without `contaminants=` in the theory, Sazerac warns that the probabilities are not used. |

`summary()` lists the components in the model and says why the contaminants are or are not among them. `contaminants=False` removes them.

**In a mixed sample, leave the type probability of spectroscopically confirmed supernovae blank** (NaN or masked), as for the first two above. They can then be outliers but not contaminants. Do not set it to 1: in a photometric sample a 1 is a classifier's answer, which can be wrong.

### How the type probabilities are used

Let q be 1 minus the type probability. The probability that an object is a contaminant, if it is not an outlier, is

w = S q / (1 - q + S q)

as in Kessler & Scolnic ([2017](https://arxiv.org/abs/1610.04677), Eqs. 6 and 7).

- **S, the parameter `contaminant_scale`,** corrects the classifier. It multiplies the odds that an object is a contaminant: at S = 1 the probabilities are right, and above 1 there are more contaminants than the classifier says. Its prior is uniform from 0 to 10.
- **The probability limit** says that no answer of the classifier is certain. q is kept between 0.001 and 0.999; change this with `PolynomialContaminants(probability_limit=)`. An object with type probability 1 then has a contaminant probability of about S times the limit. With a limit as large as 0.01 this can compete with the outlier fraction.
- **A high `outlier_fraction` can point to a poor classifier.** Contaminants that the classifier confidently calls SNe Ia have so little weight in the contaminant component that the outlier component takes them.

### The contaminant distribution

The contaminants are standardized with the same slopes as the SNe Ia. Their residuals have a mean offset and a scatter that change with redshift, following Hlozek et al. ([2012](https://arxiv.org/abs/1111.5328)). Their x1 and c have Gaussian distributions of their own.

| Parameter | Meaning | Default prior |
|---|---|---|
| `contaminant_offset` | Mean offset from μ(z) + `M_B` at three redshifts, in magnitudes; positive is fainter | `Normal(1, 1)` each |
| `contaminant_sigma` | Scatter at the same redshifts, in place of `sigma_int` | `TruncatedNormal(1, 0.5, 0.2, 3)` each |
| `contaminant_x1_mu`, `contaminant_x1_sigma` | Mean and width of x1 | `Normal(0, 1)`, `TruncatedNormal(1, 1, 0.2, 5)` |
| `contaminant_c_mu`, `contaminant_c_sigma` | Mean and width of c | `Normal(0, 0.2)`, `TruncatedNormal(0.15, 0.15, 0.02, 1)` |
| `contaminant_scale` | S, see above | `Uniform(0, 10)` |

The offset and the log of the scatter are quadratic in redshift, through their values at the three redshifts. By default these are the lowest redshift, the 98th percentile and the midpoint of the two, computed from the objects that have a type probability. Outside them, both curves are constant at the end values, so a few very distant supernovae do not stretch them. `summary()` and the coordinate `contaminant_redshift` in the results give the three values. Set your own with `redshifts=`, for example to compare fits to different samples.

**Be careful at high redshift.** Few contaminants are found there, so the prior has a large influence on the curves, and a wrong form can bias the distances. Compare fits with different `redshifts` or priors.

Change the priors and distributions as in the rest of the theory:

```python
custom = contaminated.replace(
    contaminants=PolynomialContaminants(
        redshifts=(0.1, 0.4, 0.8),
        priors={"offset": priors.Normal(1.5, 0.5)},
        distributions={
            "x1": populations.Normal(priors={"mu": priors.Normal(-0.5, 0.5)})
        },
        slopes={"c": Linear()},
    ),
    name="custom_contaminants",
)
```

- `distributions=` adds to the defaults for x1 and c. A theory with another observable needs one for it.
- `slopes=` gives the contaminants a slope of their own, here `contaminant_c_slope`. It is required for an observable whose slope every population declares for itself, because there is then no shared slope to use.
- The priors on the scatter and on S must exclude negative values. Use a `HalfNormal`, `HalfCauchy` or `Beta`, or a `Uniform` or `TruncatedNormal` with a lower bound of 0 or more.

### Writing another contaminant model

The contaminant model can be any sum of Gaussians in magnitude, x1 and c, and every number in it can depend on redshift. Subclass `Contaminants` and write `terms`. This one has a faint and a very faint group, offsets that are linear between redshifts, and an S that changes with redshift:

```python
import numpy as np
import pytensor.tensor as pt
from sazerac.contaminants import Contaminants, ContaminantTerm
from sazerac.populations import GaussianForm

NODES = (0.0, 0.3, 0.6, 1.0)


class TwoGroups(Contaminants):
    params = {
        "offset": priors.Normal(1.0, 1.0),
        "sigma": priors.TruncatedNormal(0.7, 0.3, 0.2, 3.0),
        "share": priors.Beta(4.0, 4.0),
        "scale": priors.Uniform(0.0, 10.0),
        "scale_slope": priors.Normal(0.0, 0.5),
    }

    def dims(self, z):
        return {"offset": ("node", NODES)}

    def terms(self, z, observables, **params):
        basis = np.stack([np.interp(z, NODES, row) for row in np.eye(4)], axis=1)
        offset = pt.dot(basis, params["offset"])
        width = {"x1": 1.5, "c": 0.2}
        true_values = {obs: GaussianForm(0.0, width[obs]) for obs in observables}
        return [
            ContaminantTerm(
                weight=weight,
                magnitude=GaussianForm(offset + extra, params["sigma"]),
                observables=true_values,
                standardized=True,
            )
            for weight, extra in ((params["share"], 0.0), (1 - params["share"], 1.5))
        ]

    def scale(self, z, **params):
        return params["scale"] * pt.exp(params["scale_slope"] * z)


groups = contaminated.replace(contaminants=TwoGroups(), name="two_groups")
```

- **`params`** gives each parameter's prior. Its name in the model starts with `contaminant_`, as in `contaminant_share`. A prior on a parameter called `scale` must exclude negative values.
- **`dims`** lists the parameters that are vectors, each with the name and the coordinate values of its dimension. The others are scalars. Leave it out if there are none.
- **`terms`** returns one `ContaminantTerm` per Gaussian. `z` is a NumPy array with the redshifts of the objects that have a type probability, and it is the same in every call. Each number in a term is one value for all objects (a scalar or a vector of length 1) or one per object. Sazerac must be able to tell the length when it builds the model, so do not select values with a condition on a parameter.
  - `weight`: the weights must be positive and sum to 1. Sazerac checks this only when none of them depends on a parameter.
  - `magnitude`: the mean relative to μ(z) + `M_B`, and the scatter, which replaces `sigma_int`.
  - `observables`: the distribution of the true value of every observable in the theory.
  - `standardized`: whether those true values shift the magnitude, with the slopes of the SNe Ia.
- **`scale`** returns S, as one value or one per object. Leave it out to use the parameter `scale` as a constant; `params` must then have a prior for it.
- **`slopes`** gives the contaminants slopes of their own, as a class attribute next to `params`: `slopes = {"c": Linear()}` creates `contaminant_c_slope`. The other observables use the shared slopes of the SNe Ia. It is required for an observable whose slope every population declares for itself.
- **Write the math with operators and PyTensor functions** (`pt.exp`, not `np.exp`) wherever a parameter is involved. Sazerac uses the same functions for the likelihood and for predictive draws, so there is nothing else to write. They must be smooth in the parameters.

## Predictive draws

Predictive draws of `obs` (for example `pm.sample_posterior_predictive(idata, model=analysis.model)`) are the marginal of m_B, not conditioned on the observed x1 and c. They include outliers, at the fitted fraction, and contaminants, at each supernova's fitted probability. Compare them with the population distribution of m_B. Do not pair them with the observed x1 or c: a residual-vs-x1 check would wrongly look like a failure.

## Performance

Each SN's likelihood is marginalized over its latent true values. Linear standardizations and one `BrokenLinear` are integrated in closed form and are fast. `Quadratic` and other nonlinear standardizations are integrated numerically per SN, which costs more.

Two `BrokenLinear` standardizations in one model (for example on both x1 and c) are comparatively slow. The second break is integrated numerically on both sides of the first, so one log-likelihood-and-gradient evaluation at 15,000 SNe takes about 1.35 s on an Apple M2 Pro. That is about 40 times a model with one `BrokenLinear` (33 ms) and about 55 times an all-linear one (25 ms). Sazerac emits a `sazerac.diagnostics.PerformanceWarning` when it builds such a model.

The likelihood is evaluated once for each population, once for the outliers and once for the contaminants, so the cost grows with the number of populations. Outliers double the sampling time of a model with one population and linear standardizations. With several populations the warning names the slow ones.

These times are for models without outliers:

| Standardizations (x1, c) | logp + gradient, 15,000 SNe |
|---|---|
| Linear, Linear | 25 ms |
| BrokenLinear, Linear | 33 ms |
| Quadratic, Linear | 61 ms |
| BrokenLinear, BrokenLinear | 1.35 s |
