# Usage

Sazerac is pre-alpha. The usage guide and CLI reference arrive with the loaders, spec files and CLI (design build step 8).

## Checking the model graph

You can draw a model before sampling it. This example uses three made-up supernovae:

```python
from sazerac import FlatLambdaCDM, Sazerac, SNData, SNTheory, populations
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
analysis = Sazerac(data, theory, FlatLambdaCDM())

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

A `Sazerac` object cannot be changed after it is built, so its model, `summary()` and saved description always agree. To try something different, build a second object from the first. This example continues from the one above and gives x1 a broken-linear standardization:

```python
from sazerac.standardizations import BrokenLinear

spec = analysis.theory.to_spec()  # a new dict; editing it does not affect analysis
spec["slopes"]["x1"] = BrokenLinear(break_point=0.0).to_spec()
broken_theory = SNTheory.from_spec(spec)

broken = Sazerac(analysis.data, broken_theory, analysis.cosmology, name="broken")
print(broken.summary())
```

Everything you do not edit carries over, including priors you customized. Both analyses remain available, so you can sample each and compare them.

To change only the data or the cosmology, reuse the theory as it is:

```python
from astropy.cosmology import Planck18
from sazerac import Fixed

fixed = Sazerac(analysis.data, analysis.theory, Fixed(Planck18), name="fixed")
```

This also works for component classes you write yourself, as long as they are defined at the top level of a module or notebook, not inside a function.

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
