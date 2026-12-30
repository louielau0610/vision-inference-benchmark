"""Hardware, software, CUDA, and inference backend environment diagnostics."""

from __future__ import annotations

import datetime
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil
import torch

from vision_bench.io_utils import write_json_canonical


@dataclass
class GPUInfo:
    """Metadata for a single CUDA GPU device."""

    index: int
    name: str
    total_memory_mb: float
    compute_capability: str
    multi_processor_count: int
    bf16_supported: bool


@dataclass
class EnvironmentReport:
    """Complete reproducible snapshot of the hardware and software stack."""

    timestamp_utc: str
    os_platform: str
    os_release: str
    architecture: str
    cpu_model: str
    cpu_physical_cores: int | None
    cpu_logical_cores: int | None
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    python_version: str
    pytorch_version: str
    torchvision_version: str | None
    cuda_available: bool
    cuda_runtime_version: str | None
    cudnn_version: int | None
    nvidia_driver_version: str | None
    gpu_count: int
    gpus: list[GPUInfo] = field(default_factory=list)
    tf32_matmul_allowed: bool = False
    tf32_cudnn_allowed: bool = False
    onnx_version: str | None = None
    onnxruntime_version: str | None = None
    onnxruntime_providers: list[str] = field(default_factory=list)
    tensorrt_version: str | None = None
    torch_compile_supported: bool = False
    torch_compile_note: str = ""
    triton_version: str | None = None
    in_container: bool = False
    container_runtime: str | None = None
    open_clip_version: str | None = None
    git_commit: str | None = None
    git_dirty: bool | None = None
    git_branch: str | None = None
    git_status_note: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: Path) -> None:
        write_json_canonical(path, self.to_dict())


def _detect_cpu_model() -> str:
    """Return human-readable CPU brand string across Windows, Linux, and macOS."""
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if isinstance(name, str) and name.strip():
                return name.strip()
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            for line in cpuinfo.splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _detect_nvidia_driver() -> str | None:
    """Query NVIDIA driver version via nvidia-smi if present."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:
        pass
    return None


def _safe_version(module_name: str) -> str | None:
    try:
        mod = importlib.import_module(module_name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return None


def _detect_ort_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:
        return []


def _detect_container_runtime() -> tuple[bool, str | None]:
    """Detect whether execution is occurring inside a Docker/OCI Linux container."""
    if Path("/.dockerenv").exists():
        return True, "docker"
    if Path("/run/.containerenv").exists():
        return True, "podman"
    try:
        cgroup = Path("/proc/1/cgroup").read_text(encoding="utf-8", errors="ignore").lower()
        for token in ("docker", "containerd", "kubepods", "podman"):
            if token in cgroup:
                return True, token
    except Exception:
        pass
    if os.environ.get("VISION_BENCH_IN_CONTAINER") == "1":
        return True, "env_declared"
    return False, None


def _check_torch_compile_support() -> tuple[bool, str]:
    """Check whether torch.compile is available and note backend limitations."""
    if not hasattr(torch, "compile"):
        return False, "torch.compile not present in this PyTorch build"
    triton_ver = _safe_version("triton")
    if sys.platform == "win32":
        if triton_ver is not None:
            return True, f"torch.compile available (triton {triton_ver} detected on Windows)"
        return (
            True,
            "torch.compile available; inductor may require triton/C++ compiler on Windows "
            "(will probe at runtime and record actual backend or skip cleanly)",
        )
    if triton_ver is not None:
        return True, f"torch.compile available (native Linux Triton {triton_ver})"
    return True, "torch.compile available (triton not installed; CPU/fallback compiler)"


def _detect_git_info(cwd: Path | None = None) -> tuple[str | None, bool | None, str | None, str]:
    """Inspect git SHA, dirty status, and branch with explicit unborn/non-repo diagnostics."""
    candidates = [cwd or Path.cwd(), Path(__file__).resolve().parents[2]]
    repo_dir: Path | None = None
    for cand in candidates:
        try:
            top = subprocess.check_output(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=str(cand),
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            if top:
                repo_dir = Path(top)
                break
        except Exception:
            continue

    if repo_dir is None:
        env_sha = os.environ.get("VISION_BENCH_GIT_COMMIT", "").strip()
        if env_sha:
            raw_dirty = os.environ.get("VISION_BENCH_GIT_DIRTY", "").strip().lower()
            env_dirty: bool | None = (
                True if raw_dirty in {"1", "true", "yes"} else (False if raw_dirty in {"0", "false", "no"} else None)
            )
            env_branch = os.environ.get("VISION_BENCH_GIT_BRANCH", "").strip() or None
            return env_sha, env_dirty, env_branch, "env_injected_container"
        return None, None, None, "not_a_git_repo"

    branch: str | None = None
    try:
        branch = subprocess.check_output(
            ["git", "symbolic-ref", "--short", "HEAD"],
            cwd=str(repo_dir),
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
    except Exception:
        branch = None

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
    except Exception:
        # Repository initialized but no commits exist yet
        return None, True, branch, "unborn_head"

    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_dir),
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
        dirty = bool(status)
        return commit, dirty, branch, ("dirty" if dirty else "clean")
    except Exception:
        return commit, None, branch, "status_unavailable"


def collect_environment_info(work_dir: Path | None = None) -> EnvironmentReport:
    """Capture full hardware, driver, CUDA, and Python ML stack diagnostics."""
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(str(work_dir or Path.cwd()))

    cuda_available = torch.cuda.is_available()
    gpus: list[GPUInfo] = []
    bf16_global = False
    if cuda_available:
        try:
            bf16_global = bool(torch.cuda.is_bf16_supported())
        except Exception:
            bf16_global = False
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            gpus.append(
                GPUInfo(
                    index=idx,
                    name=props.name,
                    total_memory_mb=round(props.total_memory / (1024**2), 1),
                    compute_capability=f"{props.major}.{props.minor}",
                    multi_processor_count=int(props.multi_processor_count),
                    bf16_supported=bf16_global and props.major >= 8,
                )
            )

    compile_ok, compile_note = _check_torch_compile_support()
    triton_ver = _safe_version("triton")
    in_container, container_runtime = _detect_container_runtime()
    git_commit, git_dirty, git_branch, git_status_note = _detect_git_info(work_dir)

    tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32) if cuda_available else False
    tf32_cudnn = bool(torch.backends.cudnn.allow_tf32) if cuda_available else False

    return EnvironmentReport(
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        os_platform=platform.platform(),
        os_release=platform.release(),
        architecture=platform.machine(),
        cpu_model=_detect_cpu_model(),
        cpu_physical_cores=psutil.cpu_count(logical=False),
        cpu_logical_cores=os.cpu_count(),
        ram_total_gb=round(vm.total / (1024**3), 2),
        ram_available_gb=round(vm.available / (1024**3), 2),
        disk_free_gb=round(disk.free / (1024**3), 2),
        python_version=sys.version.split()[0],
        pytorch_version=torch.__version__,
        torchvision_version=_safe_version("torchvision"),
        cuda_available=cuda_available,
        cuda_runtime_version=torch.version.cuda if cuda_available else None,
        cudnn_version=torch.backends.cudnn.version() if cuda_available else None,
        nvidia_driver_version=_detect_nvidia_driver(),
        gpu_count=len(gpus),
        gpus=gpus,
        tf32_matmul_allowed=tf32_matmul,
        tf32_cudnn_allowed=tf32_cudnn,
        onnx_version=_safe_version("onnx"),
        onnxruntime_version=_safe_version("onnxruntime"),
        onnxruntime_providers=_detect_ort_providers(),
        tensorrt_version=_safe_version("tensorrt"),
        torch_compile_supported=compile_ok,
        torch_compile_note=compile_note,
        triton_version=triton_ver,
        in_container=in_container,
        container_runtime=container_runtime,
        open_clip_version=_safe_version("open_clip"),
        git_commit=git_commit,
        git_dirty=git_dirty,
        git_branch=git_branch,
        git_status_note=git_status_note,
    )


def format_doctor_report(report: EnvironmentReport) -> str:
    """Format environment report as a clean diagnostic summary for CLI output."""
    lines = [
        "=== Vision Inference Benchmark :: Environment Doctor ===",
        f"Timestamp (UTC) : {report.timestamp_utc}",
        f"OS              : {report.os_platform} ({report.architecture})",
        f"CPU             : {report.cpu_model} ({report.cpu_physical_cores} physical / {report.cpu_logical_cores} logical cores)",
        f"RAM             : {report.ram_total_gb:.2f} GB total ({report.ram_available_gb:.2f} GB available)",
        f"Disk Free       : {report.disk_free_gb:.2f} GB",
        f"Python          : {report.python_version}",
        f"PyTorch         : {report.pytorch_version}",
        f"torchvision     : {report.torchvision_version or 'NOT INSTALLED'}",
        f"CUDA Available  : {report.cuda_available}",
    ]
    if report.cuda_available:
        lines.extend(
            [
                f"CUDA Runtime    : {report.cuda_runtime_version}",
                f"cuDNN           : {report.cudnn_version}",
                f"NVIDIA Driver   : {report.nvidia_driver_version or 'unknown'}",
                f"TF32 Matmul/cuDNN: {report.tf32_matmul_allowed} / {report.tf32_cudnn_allowed}",
            ]
        )
        for gpu in report.gpus:
            lines.append(
                f"GPU[{gpu.index}]          : {gpu.name} | {gpu.total_memory_mb:.0f} MiB | "
                f"SM {gpu.compute_capability} | {gpu.multi_processor_count} SMs | BF16={gpu.bf16_supported}"
            )
    else:
        lines.append(
            f"NVIDIA Driver   : {report.nvidia_driver_version or 'not detected'} (running in CPU mode)"
        )

    lines.extend(
        [
            f"ONNX            : {report.onnx_version or 'NOT INSTALLED'}",
            f"ONNX Runtime    : {report.onnxruntime_version or 'NOT INSTALLED'}",
            f"ORT Providers   : {', '.join(report.onnxruntime_providers) if report.onnxruntime_providers else 'none'}",
            f"TensorRT        : {report.tensorrt_version or 'NOT INSTALLED'}",
            f"torch.compile   : {report.torch_compile_supported} ({report.torch_compile_note})",
            f"Triton          : {report.triton_version or 'NOT INSTALLED'}",
            f"Container       : {report.in_container} ({report.container_runtime or 'host'})",
            f"open_clip       : {report.open_clip_version or 'NOT INSTALLED'}",
        ]
    )
    if report.git_commit:
        lines.append(
            f"Git Commit      : {report.git_commit[:12]} (branch={report.git_branch}, status={report.git_status_note})"
        )
    else:
        lines.append(f"Git Commit      : none ({report.git_status_note})")
    return "\n".join(lines)
