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
- a box for each role: intrinsic SN, cosmology, and each observable's population and standardization.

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

`slopes` and `distributions` are merged by observable, so c keeps its standardization. `populations` is replaced as a whole. Everything you do not replace carries over, including priors you customized. Without `name`, the new analysis keeps the original name.

To fit the new theory with every cosmology, use it in the loop above:

```python
broken_analyses = {
    name: broken.replace(cosmology=cosmology, name=f"broken_{name}")
    for name, cosmology in cosmologies.items()
}
```

You can also pass a whole new theory as `theory=`, but not together with `SNTheory` arguments. To remove an observable, build a new `SNTheory`. `SNTheory.replace()` works the same way on a theory alone.

## Predictive draws

Predictive draws of `obs` (for example `pm.sample_posterior_predictive(idata, model=analysis.model)`) are the marginal of m_B, not conditioned on the observed x1 and c. Compare them with the population distribution of m_B. Do not pair them with the observed x1 or c: a residual-vs-x1 check would wrongly look like a failure.

## Performance

Each SN's likelihood is marginalized over its latent true values. Linear standardizations and one `BrokenLinear` are integrated in closed form and are fast. `Quadratic` and other nonlinear standardizations are integrated numerically per SN, which costs more.

Two `BrokenLinear` standardizations in one model (for example on both x1 and c) are comparatively slow. The second break is integrated numerically on both sides of the first, so one log-likelihood-and-gradient evaluation at 15,000 SNe takes about 1.35 s on an Apple M2 Pro. That is about 40 times a model with one `BrokenLinear` (33 ms) and about 55 times an all-linear one (25 ms). Sazerac emits a `sazerac.diagnostics.PerformanceWarning` when it builds such a model.

| Standardizations (x1, c) | logp + gradient, 15,000 SNe |
|---|---|
| Linear, Linear | 25 ms |
| BrokenLinear, Linear | 33 ms |
| Quadratic, Linear | 61 ms |
| BrokenLinear, BrokenLinear | 1.35 s |
