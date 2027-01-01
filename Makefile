# Shortcuts for the scripts. `make help` lists them. Without Make, run the commands below by hand.
VENV   ?= .venv
PYTHON ?= $(shell test -x $(VENV)/bin/python && echo $(VENV)/bin/python || echo python)
JOBS   ?= 8

.DEFAULT_GOAL := help
.PHONY: help setup setup-small setup-dev prepare-data smoke-test reproduce-main reproduce-ablations reproduce-all \
        generate-figures generate-tables verify-results screen-example test lint manifest docker clean

help:  ## list the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /|/' | awk -F'|' '{printf "  %-20s %s\n", $$1, $$2}'

setup:  ## create .venv and install the tested versions (5.3 GB)
	python3.10 -m venv $(VENV)
	$(VENV)/bin/python -m pip install -r requirements.txt
	@echo "Now run: . $(VENV)/bin/activate"

setup-small:  ## the same with PyTorch for CPU only (1.3 GB)
	python3.10 -m venv $(VENV)
	$(VENV)/bin/python -m pip install torch==2.4.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
	$(VENV)/bin/python -m pip install -r requirements.txt
	@echo "Now run: . $(VENV)/bin/activate"

setup-dev:  ## add pytest, ruff and PyMuPDF to the active environment
	$(PYTHON) -m pip install -r requirements-dev.txt

prepare-data:  ## decode every recorded signal and compare it with its digest
	$(PYTHON) scripts/check_data.py

smoke-test:  ## quick evaluation: files, environment and headline results (seconds)
	$(PYTHON) scripts/verify.py --level quick

reproduce-main:  ## main evaluation: claims of Sections 3 to 7, all tables and figures (30 seconds)
	$(PYTHON) scripts/verify.py --level main --jobs $(JOBS)

reproduce-ablations:  ## the ablation, recipe and copy experiments of Section 7
	$(PYTHON) scripts/claims.py C28 C29 C30 C35 C37

reproduce-all verify-results:  ## full evaluation: also fits the detectors again and tests the bounds (about a minute)
	$(PYTHON) scripts/verify.py --level full --jobs $(JOBS)

generate-figures:  ## rebuild Figures 2 to 8
	$(PYTHON) scripts/reproduce.py --only figures --jobs $(JOBS)

generate-tables:  ## rebuild Tables 3 to 22 and Figure 1
	$(PYTHON) scripts/reproduce.py --only tables --jobs $(JOBS)

screen-example:  ## screen one Two-level and one Naive adapter with ten detectors
	$(PYTHON) scripts/screen.py --recorded two-level --jobs $(JOBS)
	$(PYTHON) scripts/screen.py --recorded naive --jobs $(JOBS)

test:  ## unit tests
	$(PYTHON) -m pytest

lint:  ## style checks
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

manifest:  ## after an edit: write SHA256SUMS and the page of reference results again
	$(PYTHON) -m analysis.tables.markdown
	$(PYTHON) scripts/make_manifest.py

docker:  ## build the container and run the full evaluation in it
	docker build -t signal-evasion .
	docker run --rm --network none signal-evasion

clean:  ## delete rebuilt results and caches
	rm -rf results/rebuilt .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -not -path './$(VENV)/*' -prune -exec rm -rf {} +
