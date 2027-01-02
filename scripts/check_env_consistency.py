#!/usr/bin/env python3
"""Verify installed dependency consistency, CPU/CUDA isolation, and single-variant ONNX Runtime."""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
import subprocess
import sys
from typing import Any


def _dist_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def check_environment_consistency(variant: str = "auto", *, run_pip_check: bool = True) -> dict[str, Any]:
    """Audit package compatibility and CPU/CUDA wheel isolation.

    Returns a machine-readable summary with `ok: bool`, `errors: list[str]`, and `packages: dict`.
    """
    errors: list[str] = []
    warnings: list[str] = []

    ort_cpu = _dist_version("onnxruntime")
    ort_gpu = _dist_version("onnxruntime-gpu")
    nvml_ver = _dist_version("nvidia-ml-py") or _dist_version("pynvml")

    packages: dict[str, str | None] = {
        "python": sys.version.split()[0],
        "torch": _dist_version("torch"),
        "torchvision": _dist_version("torchvision"),
        "onnx": _dist_version("onnx"),
        "onnxruntime": ort_cpu,
        "onnxruntime-gpu": ort_gpu,
        "nvidia-ml-py": nvml_ver,
        "numpy": _dist_version("numpy"),
        "pandas": _dist_version("pandas"),
        "scipy": _dist_version("scipy"),
        "matplotlib": _dist_version("matplotlib"),
        "pillow": _dist_version("pillow"),
        "PyYAML": _dist_version("PyYAML"),
        "psutil": _dist_version("psutil"),
    }

    # Rule 1: Never allow both onnxruntime and onnxruntime-gpu in the same environment
    if ort_cpu is not None and ort_gpu is not None:
        errors.append(
            f"Conflicting ONNX Runtime packages installed simultaneously: "
            f"onnxruntime=={ort_cpu} and onnxruntime-gpu=={ort_gpu}. "
            "Keep only onnxruntime (CPU) or onnxruntime-gpu (CUDA)."
        )

    # Rule 2: Verify PyTorch import & variant alignment
    torch_cuda_build: str | None = None
    try:
        import torch

        torch_cuda_build = torch.version.cuda
        packages["torch_runtime_version"] = torch.__version__
        packages["torch_cuda_build"] = torch_cuda_build
    except Exception as exc:
        errors.append(f"Failed to import torch: {type(exc).__name__}: {exc}")

    # Rule 3: Verify ONNX Runtime import & providers when installed
    ort_providers: list[str] = []
    if ort_cpu is not None or ort_gpu is not None:
        try:
            import onnxruntime as ort

            ort_providers = list(ort.get_available_providers())
        except Exception as exc:
            errors.append(f"Failed to import onnxruntime: {type(exc).__name__}: {exc}")

    if variant == "cpu":
        if torch_cuda_build is not None:
            errors.append(
                f"CPU variant expected CPU-only PyTorch (torch.version.cuda is None), "
                f"but found CUDA build '{torch_cuda_build}'."
            )
        if ort_gpu is not None:
            errors.append(f"CPU variant must not install onnxruntime-gpu (found {ort_gpu}).")
        if ort_cpu is None:
            errors.append("CPU variant requires onnxruntime (CPU) to be installed.")
        if "CPUExecutionProvider" not in ort_providers:
            errors.append(f"CPU variant missing CPUExecutionProvider (available: {ort_providers}).")
    elif variant == "cuda":
        if torch_cuda_build is None:
            errors.append(
                "CUDA variant expected CUDA-enabled PyTorch (torch.version.cuda != None), "
                "but found CPU-only PyTorch wheel."
            )
        if ort_cpu is not None:
            errors.append(f"CUDA variant must not install CPU onnxruntime (found {ort_cpu}).")
        if ort_gpu is None:
            errors.append("CUDA variant requires onnxruntime-gpu to be installed.")
        if "CUDAExecutionProvider" not in ort_providers:
            errors.append(
                f"CUDA variant expected CUDAExecutionProvider in onnxruntime-gpu (available: {ort_providers})."
            )
        if nvml_ver is None:
            errors.append("CUDA variant requires nvidia-ml-py for read-only GPU telemetry.")

    # Rule 4: Verify `pip check` dependency graph consistency
    pip_check_ok = True
    pip_check_output = ""
    if run_pip_check:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "check"],
            capture_output=True,
            text=True,
            check=False,
        )
        pip_check_output = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode != 0:
            pip_check_ok = False
            errors.append(f"`pip check` failed (rc={proc.returncode}): {pip_check_output}")

    return {
        "variant": variant,
        "ok": len(errors) == 0,
        "pip_check_ok": pip_check_ok,
        "pip_check_output": pip_check_output,
        "onnxruntime_providers": ort_providers,
        "packages": packages,
        "warnings": warnings,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Python environment and CPU/CUDA wheel consistency.")
    parser.add_argument(
        "--variant",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Expected deployment variant to validate.",
    )
    parser.add_argument(
        "--skip-pip-check",
        action="store_true",
        help="Skip invoking `pip check` (for unit testing).",
    )
    args = parser.parse_args(argv)

    result = check_environment_consistency(variant=args.variant, run_pip_check=not args.skip_pip_check)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["ok"]:
        for err in result["errors"]:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
