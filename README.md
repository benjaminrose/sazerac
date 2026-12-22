# Sazerac

[![Documentation Status](https://readthedocs.org/projects/sazerac/badge/?version=latest)](https://sazerac.readthedocs.io/en/latest/)

Sazerac lets you describe a Type Ia supernova cosmology analysis in astrophysical terms (data, SN theory, cosmology) and compiles it into a hierarchical Bayesian model in PyMC. It handles latent true values, standardization, mixtures of supernova populations and cosmology sampling, so a variant of an analysis is a small change to a declaration, not a rewrite of the model.

Documentation: <https://sazerac.readthedocs.io>

## Status

Pre-alpha. The API is changing and nothing is released yet.

## Install

Sazerac requires Python 3.12 or newer and uses [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/benjaminrose/sazerac.git
cd sazerac
uv sync --extra dev
```

## Example

A typical analysis fits several cosmologies to the same supernovae with the same SN theory:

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
)
from sazerac.standardizations import Linear

data = SNData.from_table(
    "supernovae.csv",
    observables=["m_B", "x1", "c"],
    errors={"m_B": "m_B_err", "x1": "x1_err", "c": "c_err"},
)
theory = SNTheory(
    distributions={"x1": populations.Normal(), "c": populations.Normal()},
    slopes={"x1": Linear(), "c": Linear()},
)
cosmologies = {
    "flat_lcdm": FlatLambdaCDM(),
    "flat_wcdm": FlatwCDM(),
    "flat_w0wacdm": Flatw0waCDM(),
    "lcdm": LambdaCDM(),  # with curvature
    "planck18": Fixed(Planck18),
}

results = {
    name: Sazerac(data, theory, cosmology, name=name).sample()
    for name, cosmology in cosmologies.items()
}
```

The default priors are wide, and supernovae alone constrain `w0` and `wa` only weakly. The [usage guide](https://sazerac.readthedocs.io/en/latest/usage.html) covers the priors, comparing the results, checking the model and changing the SN theory.

## Development

Run the spelling check, format check, lint, type check, tests and docs build with:

```bash
make check
```

Run `pre-commit install` once per clone to check spelling on each commit. See CONTRIBUTING.md for details.

## License

MIT; see the LICENSE file.

<!-- github-only -->
