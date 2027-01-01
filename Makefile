.PHONY: help install dev doctor quickstart full-gpu regions profile report test lint format clean \
        docker-build-cpu docker-build-gpu docker-doctor-cpu docker-doctor-gpu \
        docker-smoke-cpu docker-smoke-gpu docker-quickstart docker-verify docker-report

PYTHON ?= python
OUTPUT_DIR ?=
DATA_DIR ?= data
CACHE_DIR ?= cache
CONFIG ?= configs/docker_cpu_smoke.yaml
GPU_CONFIG ?= configs/docker_gpu_smoke.yaml
DEVICE ?= cpu
IMAGE_TAG ?= vision-inference-benchmark:cpu
GPU_IMAGE_TAG ?= vision-inference-benchmark:cuda

GIT_COMMIT := $(shell git rev-parse HEAD 2>/dev/null || echo unknown)
GIT_BRANCH := $(shell git symbolic-ref --short HEAD 2>/dev/null || echo unknown)
GIT_DIRTY := $(shell test -n "$$(git status --porcelain 2>/dev/null)" && echo true || echo false)
BUILD_DATE_UTC := $(shell date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || echo unknown)

help:
	@echo "Vision Inference Benchmark — Native & Docker Targets"
	@echo ""
	@echo "Docker (Recommended clean Linux entrypoints):"
	@echo "  make docker-quickstart   Build CPU image + offline doctor + synthetic benchmark + report + verify"
	@echo "  make docker-smoke-gpu    Build CUDA 12.6 image + strict GPU doctor + GPU smoke benchmark + verify"
	@echo "  make docker-build-cpu    Build CPU-only image ($(IMAGE_TAG))"
	@echo "  make docker-build-gpu    Build NVIDIA CUDA 12.6 image ($(GPU_IMAGE_TAG))"
	@echo "  make docker-doctor-cpu   Run environment doctor in CPU container (offline)"
	@echo "  make docker-doctor-gpu   Run strict GPU/CUDA/ORT-CUDA/NVML doctor in CUDA container"
	@echo "  make docker-smoke-cpu    Run offline CPU smoke workflow"
	@echo "  make docker-verify       Verify committed historical results/ read-only inside CPU container"
	@echo "  make docker-report       Regenerate report & figures for OUTPUT_DIR inside CPU container"
	@echo ""
	@echo "Configurable variables: OUTPUT_DIR DATA_DIR CACHE_DIR CONFIG GPU_CONFIG DEVICE IMAGE_TAG GPU_IMAGE_TAG"
	@echo ""
	@echo "Native Python targets:"
	@echo "  make install | dev | doctor | quickstart | full-gpu | regions | profile | report | test | lint | format | clean"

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

docker-build-cpu:
	docker build \
		--target cpu \
		--tag "$(IMAGE_TAG)" \
		--build-arg "GIT_COMMIT=$(GIT_COMMIT)" \
		--build-arg "GIT_DIRTY=$(GIT_DIRTY)" \
		--build-arg "GIT_BRANCH=$(GIT_BRANCH)" \
		--build-arg "IMAGE_TAG=$(IMAGE_TAG)" \
		--build-arg "BUILD_DATE_UTC=$(BUILD_DATE_UTC)" \
		.

docker-build-gpu:
	docker build \
		--target cuda \
		--tag "$(GPU_IMAGE_TAG)" \
		--build-arg "GIT_COMMIT=$(GIT_COMMIT)" \
		--build-arg "GIT_DIRTY=$(GIT_DIRTY)" \
		--build-arg "GIT_BRANCH=$(GIT_BRANCH)" \
		--build-arg "IMAGE_TAG=$(GPU_IMAGE_TAG)" \
		--build-arg "BUILD_DATE_UTC=$(BUILD_DATE_UTC)" \
		.

docker-doctor-cpu:
	docker run --rm --init --network none "$(IMAGE_TAG)" doctor

docker-doctor-gpu:
	docker run --rm --init --gpus all --network none "$(GPU_IMAGE_TAG)" \
		doctor --require-cuda --require-onnx-cuda --require-telemetry

docker-quickstart:
	bash scripts/docker_smoke_test.sh \
		--mode cpu-quickstart \
		--output-dir "$(if $(OUTPUT_DIR),$(OUTPUT_DIR),outputs/docker_quickstart)" \
		--data-dir "$(DATA_DIR)" \
		--cache-dir "$(CACHE_DIR)" \
		--config "$(CONFIG)" \
		--device "$(DEVICE)" \
		--image-tag "$(IMAGE_TAG)"

docker-smoke-cpu:
	bash scripts/docker_smoke_test.sh \
		--mode cpu-smoke \
		--output-dir "$(if $(OUTPUT_DIR),$(OUTPUT_DIR),outputs/cpu_smoke)" \
		--data-dir "$(DATA_DIR)" \
		--cache-dir "$(CACHE_DIR)" \
		--config "$(CONFIG)" \
		--device "$(DEVICE)" \
		--image-tag "$(IMAGE_TAG)"

docker-smoke-gpu:
	bash scripts/docker_smoke_test.sh \
		--mode gpu-smoke \
		--output-dir "$(if $(OUTPUT_DIR),$(OUTPUT_DIR),outputs/gpu_smoke)" \
		--data-dir "$(DATA_DIR)" \
		--cache-dir "$(CACHE_DIR)" \
		--config "$(GPU_CONFIG)" \
		--device cuda \
		--image-tag "$(GPU_IMAGE_TAG)"

docker-verify:
	bash scripts/docker_smoke_test.sh \
		--mode verify-historical \
		--image-tag "$(IMAGE_TAG)"

docker-report:
	@OUT="$(if $(OUTPUT_DIR),$(OUTPUT_DIR),outputs/docker_quickstart)"; \
	if [ ! -d "$$OUT" ]; then echo "ERROR: OUTPUT_DIR '$$OUT' does not exist." >&2; exit 2; fi; \
	USER_ARGS=""; \
	if [ "$$(uname -s)" = "Linux" ]; then USER_ARGS="--user $$(id -u):$$(id -g)"; fi; \
	docker run --rm --init --network none $$USER_ARGS \
		-v "$$(cd -- "$$OUT" && pwd):/workspace/outputs" \
		"$(IMAGE_TAG)" \
		report --input /workspace/outputs --figures-dir /workspace/outputs/figures
