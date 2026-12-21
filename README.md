# Sazerac

Sazerac lets you describe a Type Ia supernova cosmology analysis in astrophysical terms (data, SN theory, cosmology) and compiles it into a hierarchical Bayesian model in PyMC. It handles latent true values, standardization and cosmology sampling (population mixtures are planned), so a variant of an analysis is a small change to a declaration, not a rewrite of the model.

## Status

Pre-alpha. The API is changing and nothing is released yet.

## Install

Sazerac requires Python 3.12 or newer and uses [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/benjaminrose/sazerac.git
cd sazerac
uv sync --extra dev
```

## Development

Run the format check, lint, type check, tests and docs build with:

```bash
make check
```

## License

MIT; see the LICENSE file.

<!-- github-only -->
