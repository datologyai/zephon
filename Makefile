# Project makefile (uv + pytest)

UV ?= uv
PY ?= $(UV) run
PYTEST ?= pytest
EXTRA_ARGS ?=

.PHONY: help setup test integration fuzz packaging lint format docs typecheck-public verifytypes

help:
	@echo "Targets:"
	@echo "  setup           - Create dev/test environment via uv"
	@echo "  test            - Run pytest ($(EXTRA_ARGS) optional)"
	@echo "  integration     - Run integration tests"
	@echo "  fuzz            - Run property-based fuzz tests"
	@echo "  packaging       - Build the wheel/sdist and smoke-test the artifacts"
	@echo "  lint            - Check formatting, linting, and types"
	@echo "  format          - Format code and fix lint issues"
	@echo "  docs            - Build HTML documentation"
	@echo "  typecheck-public - Type-check the public-API consumer fixture"
	@echo "  verifytypes     - Public-API type-completeness / leak gate"

setup:
	$(UV) sync --group dev --group test

test:
	$(PY) $(PYTEST) $(EXTRA_ARGS)

integration:
	$(PY) $(PYTEST) --run-integration tests/integration $(EXTRA_ARGS)

fuzz:
	$(PY) $(PYTEST) tests/fuzzing $(EXTRA_ARGS)

packaging:
	$(PY) $(PYTEST) --run-packaging tests/packaging $(EXTRA_ARGS)

lint:
	./linting/lint.sh --check

format:
	./linting/lint.sh

docs:
	cd docs && $(MAKE) html

# Plain `ty check` already includes tests/typing; this target runs the
# public-API consumer fixture standalone.
typecheck-public:
	$(PY) ty check tests/typing

# Public-API type-completeness / leak gate. Builds the wheel and runs
# pyright --verifytypes against a clean install (editable installs report
# "no py.typed found"), asserting no unreviewed incomplete symbols.
verifytypes:
	$(PY) $(PYTEST) --run-packaging tests/packaging -k verifytypes $(EXTRA_ARGS)
