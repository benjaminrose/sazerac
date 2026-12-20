## 
## ============================================

.DEFAULT_GOAL := help

install:## (not implemented) Initialize local dev environment

update_install:## (not implemented) Update local dev environment

test:## Run tests
	pytest

run: ## (not implemented)

help:  ## Displays this message
	@echo "Commands for unity"
	#@echo " "
	#@echo "Use -B or --always-make to force all dependencies to rerun."
	@echo " "
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

.PHONY: help install update_install run
