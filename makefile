## 
## ============================================

.DEFAULT_GOAL := help

PYTEST_ARGS ?=

install:## (not implemented) Initialize local dev environment

update_install:## (not implemented) Update local dev environment

test:## Run tests
	uv run pytest

docs:## Build API docs (warnings are errors)
	uv run --extra docs sphinx-build -W -b html docs docs/_build

spell:## Check spelling in code and prose
	uv run codespell

check:## Run spelling, format check, lint, mypy, tests and docs build
	uv run codespell
	uv run ruff format --check src tests scripts benchmarks
	uv run ruff check src tests scripts benchmarks
	uv run mypy
	uv run pytest $(PYTEST_ARGS)
	$(MAKE) docs

run: ## (not implemented)

help:  ## Displays this message
	@echo "Commands for sazerac"
	#@echo " "
	#@echo "Use -B or --always-make to force all dependencies to rerun."
	@echo " "
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

.PHONY: help install update_install run test docs spell check
