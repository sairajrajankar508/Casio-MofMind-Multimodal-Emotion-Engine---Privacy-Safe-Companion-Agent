PY ?= python

.PHONY: all download data triplets train export index serve test lint experiments reports

all: download data triplets train export index
	$(PY) -m mofmind.cli serve

download:
	$(PY) scripts/download_data.py
data:
	$(PY) scripts/make_manuals.py
	$(PY) -m mofmind.cli data
triplets:
	$(PY) -m mofmind.cli triplets
train:
	$(PY) -m mofmind.cli train
export:
	$(PY) -m mofmind.cli export
index:
	$(PY) -m mofmind.cli index
serve:
	$(PY) -m mofmind.cli serve
test:
	$(PY) -m pytest --cov=mofmind --cov-report=term-missing
lint:
	ruff check .
	ruff format --check .
	mypy --strict mofmind/
experiments:
	$(PY) scripts/run_experiments.py
reports:
	$(PY) scripts/run_agent_eval.py
	$(PY) scripts/benchmark.py
	$(PY) scripts/make_figures.py
