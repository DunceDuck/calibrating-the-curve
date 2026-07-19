.PHONY: install test lint format data all

PYTHON ?= python3
PIP ?= $(PYTHON) -m pip

install:
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m ruff format --check src tests scripts

format:
	$(PYTHON) -m ruff format src tests scripts
	$(PYTHON) -m ruff check --fix src tests scripts

# Build the point-in-time datasets (PROJECT_PLAN.md sections 7 and 26).
# These entry points are stubs for now and fail loudly until implemented.
# Real data fetches are run manually by the user - never in tests or CI.
data:
	$(PYTHON) -m src.data.build_fomc_event_table
	$(PYTHON) -m src.data.fetch_zq_settlements
	$(PYTHON) -m src.data.fetch_fedwatch
	$(PYTHON) -m src.data.fetch_alfred
	$(PYTHON) -m src.data.fetch_fomc_docs

all: install lint test
