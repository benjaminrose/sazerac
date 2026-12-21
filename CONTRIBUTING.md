# Contributor Guide

Thank you for your interest in improving Sazerac. The project is open source under the [MIT license] and welcomes bug reports, feature requests and pull requests.

- [Source code]
- [Documentation]
- [Issue tracker]
- [Code of conduct]

[MIT license]: https://opensource.org/licenses/mit
[source code]: https://github.com/benjaminrose/sazerac
[documentation]: https://sazerac.readthedocs.io/
[issue tracker]: https://github.com/benjaminrose/sazerac/issues

## Reporting a bug

Report bugs on the [issue tracker]. Include:

- your operating system and Python version;
- the Sazerac version;
- what you did, what you expected and what happened instead.

A minimal script or test case that reproduces the problem is the fastest way to get it fixed.

## Requesting a feature

Request features on the [issue tracker]. Please open an issue before starting work on a larger change, so the approach can be discussed first.

## Setting up a development environment

You need Python 3.12 or newer and [uv]. Then:

```console
$ git clone https://github.com/benjaminrose/sazerac.git
$ cd sazerac
$ uv sync --extra dev --extra docs
$ pre-commit install
```

`pre-commit install` adds a Git hook that runs [codespell] on the files in each commit. Install [pre-commit] itself with `uv tool install pre-commit` if you don't have it.

[uv]: https://docs.astral.sh/uv/
[codespell]: https://github.com/codespell-project/codespell
[pre-commit]: https://pre-commit.com/

## Testing

Run the spelling check, format check, lint, type check, tests and docs build with:

```console
$ make check
```

Skip the slow sampling tests with `make check PYTEST_ARGS='-m "not slow"'`. Tests use [pytest] and live in `tests/`.

[pytest]: https://docs.pytest.org/

## Submitting changes

Open a [pull request] into `main`. Each pull request should hold one change and:

- pass `make check` without errors or warnings;
- include tests for new behavior;
- update the documentation and add a line under `## [Unreleased]` in `CHANGELOG.md`.

Early drafts are welcome.

[pull request]: https://github.com/benjaminrose/sazerac/pulls

<!-- github-only -->

[code of conduct]: CODE_OF_CONDUCT.md
