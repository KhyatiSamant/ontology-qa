PYTHON ?= python

.PHONY: test lint run ui

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests
	$(PYTHON) -m mypy src tests

run:
	$(PYTHON) -m ontology_qa stats

ui:
	$(PYTHON) -m streamlit run src/ontology_qa/app.py
