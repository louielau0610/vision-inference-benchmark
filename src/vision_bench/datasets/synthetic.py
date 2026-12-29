"""Fixed-seed synthetic tensor generators strictly scoped to performance benchmarking."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SyntheticDatasetMeta:
    """Explicit provenance tag preventing synthetic inputs from being reported as real accuracy."""

    name: str = "synthetic_gaussian"
    seed: int = 42
    is_real_data: bool = False
    task_accuracy_valid: bool = False
    note: str = (
        "Synthetic inputs are valid for throughput, latency, memory, and numerical "
        "deviation checks, never for reporting real-world task accuracy."
    )


def generate_synthetic_batch(
    batch_size: int,
    channels: int = 3,
    height: int = 224,
    width: int = 224,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    pin_memory: bool = False,
) -> torch.Tensor:
    """Create a reproducible normalized synthetic image batch on the target device."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    tensor = torch.randn((batch_size, channels, height, width), generator=gen, dtype=dtype)
    target = torch.device(device)
    if target.type == "cpu":
        if pin_memory and torch.cuda.is_available():
            return tensor.pin_memory()
        return tensor
    return tensor.to(device=target, non_blocking=False)
