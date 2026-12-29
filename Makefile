.PHONY: install dev doctor quickstart full-gpu regions profile report test lint format clean

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e .

dev:
	$(PYTHON) -m pip install -e ".[dev,onnx]"

doctor:
	vision-bench doctor

quickstart:
	vision-bench run --config configs/quickstart.yaml

full-gpu:
	vision-bench run --config configs/full_gpu.yaml

regions:
	vision-bench regions --config configs/regions.yaml

profile:
	vision-bench profile --config configs/profiling.yaml

report:
	vision-bench report --input results/

test:
	pytest -q

lint:
	ruff check src tests scripts

format:
	ruff format src tests scripts

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
