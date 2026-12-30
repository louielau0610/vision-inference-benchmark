.PHONY: install dev doctor quickstart full-gpu regions profile report test lint format clean docker-audit docker-cpu-test docker-gpu-build docker-gpu-validate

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

docker-audit:
	docker build -f docker/Dockerfile.cpu --target audit -t vision-bench:audit .
	docker run --rm -v "$(CURDIR)/results:/workspace/results:ro" vision-bench:audit provenance --input /workspace/results/full_gpu
	docker run --rm -v "$(CURDIR)/results:/workspace/results:ro" vision-bench:audit provenance --input /workspace/results/baseline_stability
	docker run --rm -v "$(CURDIR)/results:/workspace/results:ro" vision-bench:audit provenance --input /workspace/results/baseline_stability_g6

docker-cpu-test:
	docker build -f docker/Dockerfile.cpu --target cpu-full -t vision-bench:cpu .
	docker run --rm -v "$(CURDIR)/results:/workspace/results:ro" --entrypoint pytest vision-bench:cpu -q -m "not gpu"

docker-gpu-build:
	docker build -f docker/Dockerfile.cuda -t vision-bench:cuda .

docker-gpu-validate:
	bash scripts/run_docker_gpu.sh --build
