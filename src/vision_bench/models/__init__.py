"""Unified model registry for vision-inference-benchmark."""

from vision_bench.models.registry import (
    SUPPORTED_MODELS,
    LoadedModel,
    ModelSpec,
    list_models,
    load_model,
)

__all__ = [
    "SUPPORTED_MODELS",
    "LoadedModel",
    "ModelSpec",
    "list_models",
    "load_model",
]
