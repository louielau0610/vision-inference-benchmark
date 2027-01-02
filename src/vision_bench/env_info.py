"""Hardware, software, CUDA, container, and inference backend environment diagnostics."""

from __future__ import annotations

import contextlib
import datetime
import importlib
import importlib.metadata as importlib_metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil
import torch

from vision_bench.io_utils import write_json_canonical

DEFAULT_BUILD_METADATA_PATH = Path("/etc/vision-bench/build-metadata.json")
_ALLOWED_BUILD_METADATA_KEYS = frozenset(
    {
        "source_git_commit",
        "source_git_dirty",
        "source_git_branch",
        "image_tag",
        "image_variant",
        "base_image",
        "constraints_file",
        "constraints_sha256",
        "build_date_utc",
        "python_version_at_build",
    }
)
_TRACKED_PACKAGES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "onnx",
    "onnxruntime",
    "onnxruntime-gpu",
    "nvidia-ml-py",
    "numpy",
    "pandas",
    "scipy",
    "matplotlib",
    "pillow",
    "PyYAML",
    "psutil",
)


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
class DiagnosticCheck:
    """Structured machine-readable status check produced by `vision-bench doctor`."""

    name: str
    status: str  # "PASS", "WARN", "FAIL", "UNAVAILABLE", "SKIPPED"
    required: bool
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EnvironmentReport:
    """Complete reproducible snapshot of the hardware, software, and container stack."""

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
    open_clip_version: str | None = None
    git_commit: str | None = None
    git_dirty: bool | None = None
    git_branch: str | None = None
    git_status_note: str = "unknown"
    # Deployment, diagnostic probe, and container provenance fields (backwards-compatible defaults)
    onnxruntime_package: str | None = None
    onnxruntime_cuda_probe_ok: bool | None = None
    onnxruntime_cuda_probe_detail: str = ""
    cuda_execution_ok: bool | None = None
    cuda_execution_detail: str = ""
    nvml_available: bool = False
    nvml_version: str | None = None
    nvml_detail: str = ""
    container_runtime: dict[str, Any] = field(default_factory=dict)
    build_metadata: dict[str, Any] = field(default_factory=dict)
    resolved_packages: dict[str, str | None] = field(default_factory=dict)
    output_dir_checked: str | None = None
    output_dir_writable: bool | None = None
    output_dir_detail: str = ""
    doctor_status: str = "PASS"
    diagnostic_checks: list[DiagnosticCheck] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: Path) -> None:
        write_json_canonical(path, self.to_dict())


def _dist_version(dist_name: str) -> str | None:
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def _collect_resolved_packages() -> dict[str, str | None]:
    return {pkg: _dist_version(pkg) for pkg in _TRACKED_PACKAGES}


def _detect_ort_package() -> tuple[str | None, str | None, str | None]:
    """Return (ort_package_label, cpu_ver, gpu_ver) distinguishing CPU vs GPU vs conflict."""
    cpu_v = _dist_version("onnxruntime")
    gpu_v = _dist_version("onnxruntime-gpu")
    if cpu_v is not None and gpu_v is not None:
        return "conflict_both", cpu_v, gpu_v
    if gpu_v is not None:
        return "onnxruntime-gpu", cpu_v, gpu_v
    if cpu_v is not None:
        return "onnxruntime", cpu_v, gpu_v
    return None, None, None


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


def _check_torch_compile_support() -> tuple[bool, str]:
    """Check whether torch.compile is available and note backend limitations."""
    if not hasattr(torch, "compile"):
        return False, "torch.compile not present in this PyTorch build"
    if sys.platform == "win32":
        has_triton = _safe_version("triton") is not None
        if has_triton:
            return True, "torch.compile available (triton detected on Windows)"
        return (
            True,
            "torch.compile available; inductor may require triton/C++ compiler on Windows "
            "(will probe at runtime and record actual backend or skip cleanly)",
        )
    return True, "torch.compile available"


def _detect_container_runtime() -> dict[str, Any]:
    """Detect whether running inside a container and capture non-sensitive runtime user info."""
    in_container = False
    indicator = "host"
    if Path("/.dockerenv").exists():
        in_container = True
        indicator = "dockerenv"
    elif Path("/run/.containerenv").exists():
        in_container = True
        indicator = "containerenv"
    elif sys.platform.startswith("linux"):
        try:
            cgroup = Path("/proc/1/cgroup").read_text(encoding="utf-8", errors="ignore")
            for tok in ("docker", "containerd", "kubepods", "podman", "libpod"):
                if tok in cgroup.lower():
                    in_container = True
                    indicator = f"cgroup:{tok}"
                    break
        except Exception:
            pass

    uid: int | None = None
    gid: int | None = None
    non_root: bool | None = None
    if hasattr(os, "getuid"):
        uid = int(os.getuid())
        gid = int(os.getgid())
        non_root = uid != 0

    return {
        "in_container": in_container,
        "runtime_indicator": indicator,
        "uid": uid,
        "gid": gid,
        "non_root": non_root,
    }


def _load_build_metadata(metadata_path: Path | None = None) -> dict[str, Any]:
    """Read allowlisted build-time container metadata (never reads secret env vars or tokens)."""
    env_override = os.environ.get("VISION_BENCH_BUILD_METADATA_PATH")
    target = metadata_path or (Path(env_override) if env_override else DEFAULT_BUILD_METADATA_PATH)
    base: dict[str, Any] = {
        "available": False,
        "metadata_source": "unavailable",
        "source_git_commit": None,
        "source_git_dirty": None,
        "source_git_branch": None,
        "image_tag": None,
        "image_variant": None,
        "base_image": None,
        "constraints_file": None,
        "constraints_sha256": None,
        "build_date_utc": None,
        "python_version_at_build": None,
    }
    if not target.exists():
        return base
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return base
    except Exception:
        return base

    out = dict(base)
    out["available"] = True
    out["metadata_source"] = str(target)
    for k in _ALLOWED_BUILD_METADATA_KEYS:
        if k in raw:
            val = raw[k]
            if isinstance(val, str) and val.strip().lower() in {"", "unknown", "none", "null"}:
                out[k] = None
            else:
                out[k] = val
    return out


def _detect_git_info(
    cwd: Path | None = None,
    build_metadata: dict[str, Any] | None = None,
) -> tuple[str | None, bool | None, str | None, str]:
    """Inspect runtime git repo first; fall back honestly to build-time metadata in containers."""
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
        bm = build_metadata or {}
        b_commit = bm.get("source_git_commit")
        b_dirty = bm.get("source_git_dirty")
        b_branch = bm.get("source_git_branch")
        if isinstance(b_commit, str) and b_commit.strip():
            if isinstance(b_dirty, bool):
                note = "build_metadata_dirty" if b_dirty else "build_metadata_clean"
            else:
                b_dirty = None
                note = "build_metadata_dirty_unknown"
            return b_commit.strip(), b_dirty, (str(b_branch) if b_branch else None), note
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


def probe_cuda_execution() -> tuple[bool, str, dict[str, Any]]:
    """Verify real CUDA tensor compute + CUDA Event timing (goes beyond torch.cuda.is_available())."""
    if not torch.cuda.is_available():
        return False, "torch.cuda.is_available() is False", {}
    try:
        dev = torch.device("cuda:0")
        a = torch.ones((16, 16), dtype=torch.float32, device=dev)
        b = torch.ones((16, 16), dtype=torch.float32, device=dev)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        c = a @ b
        e1.record()
        torch.cuda.synchronize(dev)
        elapsed_ms = float(e0.elapsed_time(e1))
        val = float(c[0, 0].item())
        if abs(val - 16.0) > 1e-3:
            return False, f"CUDA probe matmul returned unexpected value {val} (expected 16.0)", {}
        return (
            True,
            f"Real CUDA matmul + CUDA Event timing succeeded on {torch.cuda.get_device_name(0)} ({elapsed_ms:.3f} ms)",
            {"probe_matmul_ms": round(elapsed_ms, 4), "device_name": torch.cuda.get_device_name(0)},
        )
    except Exception as exc:
        return False, f"CUDA execution probe failed: {type(exc).__name__}: {exc}", {}


def probe_onnxruntime_cuda() -> tuple[bool, str, dict[str, Any]]:
    """Verify ONNX Runtime CUDAExecutionProvider actually executes a GPU op with zero CPU fallback."""
    try:
        import numpy as np
        import onnxruntime as ort
        from onnx import TensorProto, helper
    except ImportError as exc:
        return False, f"onnx or onnxruntime not installed: {exc}", {}

    avail = list(ort.get_available_providers())
    if "CUDAExecutionProvider" not in avail:
        return (
            False,
            f"CUDAExecutionProvider unavailable in onnxruntime (available: {avail})",
            {"available_providers": avail, "active_providers": []},
        )

    # Register PyTorch CUDA/cuDNN libraries if present
    with contextlib.suppress(Exception):
        from vision_bench.backends.onnx_runtime import _ensure_cuda_dlls_for_ort

        _ensure_cuda_dlls_for_ort()

    try:
        x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
        y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
        node = helper.make_node("Relu", inputs=["x"], outputs=["y"])
        graph = helper.make_graph([node], "cuda_probe_relu", [x_info], [y_info])
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 13)],
            ir_version=9,
        )
        model_bytes = model.SerializeToString()

        # Disable both graph partitioning onto CPU and Python's automatic EP retry.
        options = ort.SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        sess = ort.InferenceSession(model_bytes, sess_options=options, providers=["CUDAExecutionProvider"])
        sess.disable_fallback()
        active = list(sess.get_providers())
        if "CUDAExecutionProvider" not in active:
            return (
                False,
                f"ONNX Runtime silently fell back from CUDAExecutionProvider (active: {active})",
                {"available_providers": avail, "active_providers": active},
            )
        inp = np.array([[1.0, -2.0, 3.5, -0.5]], dtype=np.float32)
        out = sess.run(["y"], {"x": inp})[0]
        active = list(sess.get_providers())
        if not active or active[0] != "CUDAExecutionProvider":
            return (
                False,
                f"ONNX Runtime lost CUDAExecutionProvider during execution (active: {active})",
                {"available_providers": avail, "active_providers": active},
            )
        expected = np.array([[1.0, 0.0, 3.5, 0.0]], dtype=np.float32)
        if not np.allclose(out, expected):
            return (
                False,
                f"ONNX Runtime CUDA probe produced unexpected output {out.tolist()}",
                {"available_providers": avail, "active_providers": active},
            )
        return (
            True,
            f"ONNX Runtime CUDAExecutionProvider verified with live GPU op (active: {active})",
            {"available_providers": avail, "active_providers": active},
        )
    except Exception as exc:
        return (
            False,
            f"ONNX Runtime CUDAExecutionProvider probe failed: {type(exc).__name__}: {exc}",
            {"available_providers": avail, "active_providers": []},
        )


def probe_nvml_telemetry() -> tuple[bool, str, dict[str, Any]]:
    """Run a strictly read-only NVML open/poll/close probe distinguishing missing pkg vs permissions."""
    nvml_pkg_ver = _dist_version("nvidia-ml-py") or _dist_version("pynvml")
    try:
        from vision_bench.telemetry.backends import NVMLTelemetryBackend
    except Exception as exc:
        return False, f"Telemetry module import failed: {exc}", {"nvml_package_version": nvml_pkg_ver}

    backend = NVMLTelemetryBackend(device_index=0, include_torch_cuda=False)
    try:
        backend.open(interval_ms=100.0)
        sample = backend.poll()
        return (
            True,
            (
                f"NVML read-only probe succeeded on {sample.device_name or 'GPU 0'} "
                f"(clock={sample.sm_clock_mhz} MHz, temp={sample.temperature_c} C, "
                f"power={sample.power_draw_w} W)"
            ),
            {
                "nvml_package_version": nvml_pkg_ver,
                "gpu_uuid": sample.gpu_uuid,
                "device_name": sample.device_name,
                "sm_clock_mhz": sample.sm_clock_mhz,
                "temperature_c": sample.temperature_c,
                "power_draw_w": sample.power_draw_w,
            },
        )
    except ImportError as exc:
        return (
            False,
            f"nvidia-ml-py / pynvml not installed ({exc})",
            {"nvml_package_version": nvml_pkg_ver, "failure_category": "missing_package"},
        )
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        low = msg.lower()
        if "permission" in low or "access" in low:
            cat = "permission_denied"
        elif "library" in low or "driver" in low or "notfound" in low:
            cat = "driver_or_library_unavailable"
        else:
            cat = "nvml_probe_failed"
        return (
            False,
            f"NVML read-only probe unavailable ({cat}): {msg}",
            {"nvml_package_version": nvml_pkg_ver, "failure_category": cat},
        )
    finally:
        with contextlib.suppress(Exception):
            backend.close()


def probe_output_dir_writability(path: Path) -> tuple[bool, str]:
    """Check whether `path` (or its nearest existing parent) is writable without leaving stray files."""
    try:
        if path.exists():
            if not path.is_dir():
                return False, f"Output path '{path}' exists and is not a directory."
            probe_file = path / f".vision_bench_write_probe_{os.getpid()}_{int(time.time() * 1000)}.tmp"
            probe_file.write_text("probe\n", encoding="utf-8")
            probe_file.unlink()
            return True, f"Output directory '{path}' exists and is writable."

        parent = path.resolve().parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if not parent.exists() or not parent.is_dir():
            return False, f"No existing writable parent directory found for '{path}'."
        probe_file = parent / f".vision_bench_write_probe_{os.getpid()}_{int(time.time() * 1000)}.tmp"
        probe_file.write_text("probe\n", encoding="utf-8")
        probe_file.unlink()
        return True, f"Output directory '{path}' does not exist yet; parent '{parent}' is writable."
    except PermissionError as exc:
        return False, f"Permission denied writing to '{path}': {exc}"
    except OSError as exc:
        return False, f"Filesystem write probe failed for '{path}': {exc}"


def _safe_cudnn_version(cuda_available: bool) -> int | None:
    if not cuda_available:
        return None
    try:
        return torch.backends.cudnn.version()
    except Exception:
        return None


def collect_environment_info(
    work_dir: Path | None = None,
    *,
    build_metadata_path: Path | None = None,
) -> EnvironmentReport:
    """Capture full hardware, driver, CUDA, container, and Python ML stack diagnostics."""
    vm = psutil.virtual_memory()
    disk_target = work_dir if (work_dir is not None and work_dir.exists()) else Path.cwd()
    disk = shutil.disk_usage(str(disk_target))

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
    container_rt = _detect_container_runtime()
    build_meta = _load_build_metadata(build_metadata_path)
    git_commit, git_dirty, git_branch, git_status_note = _detect_git_info(work_dir, build_meta)
    ort_pkg, _, _ = _detect_ort_package()
    nvml_ver = _dist_version("nvidia-ml-py") or _dist_version("pynvml")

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
        cudnn_version=_safe_cudnn_version(cuda_available),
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
        open_clip_version=_safe_version("open_clip"),
        git_commit=git_commit,
        git_dirty=git_dirty,
        git_branch=git_branch,
        git_status_note=git_status_note,
        onnxruntime_package=ort_pkg,
        nvml_version=nvml_ver,
        container_runtime=container_rt,
        build_metadata=build_meta,
        resolved_packages=_collect_resolved_packages(),
    )


def run_environment_doctor(
    *,
    require_cuda: bool = False,
    require_onnx_cuda: bool = False,
    require_telemetry: bool = False,
    output_dir: Path | None = None,
    build_metadata_path: Path | None = None,
) -> EnvironmentReport:
    """Run complete environment diagnostics with explicit PASS/WARN/FAIL/UNAVAILABLE/SKIPPED checks.

    Never downloads data/models and never modifies system settings.
    """
    rep = collect_environment_info(work_dir=output_dir, build_metadata_path=build_metadata_path)
    checks: list[DiagnosticCheck] = []

    # 1. OS, Python, and host memory
    checks.append(
        DiagnosticCheck(
            name="os_and_python",
            status="PASS",
            required=True,
            detail=(
                f"{rep.os_platform} ({rep.architecture}), Python {rep.python_version}, "
                f"{rep.cpu_physical_cores}/{rep.cpu_logical_cores} cores, "
                f"{rep.ram_available_gb:.2f}/{rep.ram_total_gb:.2f} GB RAM free"
            ),
        )
    )

    # 2. PyTorch & Torchvision stack
    if rep.torchvision_version is None:
        checks.append(
            DiagnosticCheck(
                name="pytorch_stack",
                status="FAIL",
                required=True,
                detail=f"PyTorch {rep.pytorch_version} installed, but torchvision is missing.",
            )
        )
    else:
        checks.append(
            DiagnosticCheck(
                name="pytorch_stack",
                status="PASS",
                required=True,
                detail=(
                    f"PyTorch {rep.pytorch_version}, torchvision {rep.torchvision_version}, "
                    f"TF32(matmul={rep.tf32_matmul_allowed}, cudnn={rep.tf32_cudnn_allowed})"
                ),
            )
        )

    # 3. ONNX Runtime single-variant dependency consistency
    if rep.onnxruntime_package == "conflict_both":
        checks.append(
            DiagnosticCheck(
                name="dependency_consistency",
                status="FAIL",
                required=True,
                detail=(
                    "Both 'onnxruntime' and 'onnxruntime-gpu' are installed simultaneously; "
                    "this causes broken GPU provider resolution."
                ),
                metrics={
                    "onnxruntime": rep.resolved_packages.get("onnxruntime"),
                    "onnxruntime-gpu": rep.resolved_packages.get("onnxruntime-gpu"),
                },
            )
        )
    else:
        checks.append(
            DiagnosticCheck(
                name="dependency_consistency",
                status="PASS",
                required=True,
                detail=f"No conflicting ONNX Runtime packages detected (installed: {rep.onnxruntime_package or 'none'}).",
            )
        )

    # 4. CUDA visibility vs. real GPU compute execution
    if rep.cuda_available:
        checks.append(
            DiagnosticCheck(
                name="cuda_visibility",
                status="PASS",
                required=require_cuda or require_onnx_cuda,
                detail=(
                    f"{rep.gpu_count} CUDA GPU(s) visible; CUDA {rep.cuda_runtime_version}, "
                    f"cuDNN {rep.cudnn_version}, driver {rep.nvidia_driver_version or 'unknown'}"
                ),
                metrics={"gpu_count": rep.gpu_count, "cuda_runtime_version": rep.cuda_runtime_version},
            )
        )
        cuda_ok, cuda_detail, cuda_metrics = probe_cuda_execution()
        rep.cuda_execution_ok = cuda_ok
        rep.cuda_execution_detail = cuda_detail
        checks.append(
            DiagnosticCheck(
                name="cuda_execution",
                status="PASS" if cuda_ok else "FAIL",
                required=require_cuda or require_onnx_cuda,
                detail=cuda_detail,
                metrics=cuda_metrics,
            )
        )
    else:
        rep.cuda_execution_ok = False
        rep.cuda_execution_detail = "CUDA unavailable (torch.cuda.is_available() is False)"
        drv_note = (
            f"NVIDIA driver {rep.nvidia_driver_version} detected on host, but PyTorch CUDA is unavailable"
            if rep.nvidia_driver_version
            else "No CUDA runtime or GPU detected (CPU-only environment)"
        )
        checks.append(
            DiagnosticCheck(
                name="cuda_visibility",
                status="FAIL" if (require_cuda or require_onnx_cuda) else "UNAVAILABLE",
                required=require_cuda or require_onnx_cuda,
                detail=drv_note,
            )
        )
        checks.append(
            DiagnosticCheck(
                name="cuda_execution",
                status="FAIL" if require_cuda else "SKIPPED",
                required=require_cuda,
                detail=(
                    "CUDA was explicitly required (--require-cuda), but GPU execution is unavailable."
                    if require_cuda
                    else "Skipped because CUDA is not available on this host."
                ),
            )
        )

    # 5. ONNX Runtime CPU / CUDA provider execution verification
    if rep.onnxruntime_version is None:
        rep.onnxruntime_cuda_probe_ok = False
        rep.onnxruntime_cuda_probe_detail = "onnxruntime is not installed"
        checks.append(
            DiagnosticCheck(
                name="onnxruntime_backend",
                status="FAIL" if require_onnx_cuda else "UNAVAILABLE",
                required=require_onnx_cuda,
                detail="onnxruntime is not installed.",
            )
        )
    elif require_onnx_cuda or rep.cuda_available:
        ort_ok, ort_detail, ort_metrics = probe_onnxruntime_cuda()
        rep.onnxruntime_cuda_probe_ok = ort_ok
        rep.onnxruntime_cuda_probe_detail = ort_detail
        if ort_ok:
            ort_status = "PASS"
        elif require_onnx_cuda:
            ort_status = "FAIL"
        else:
            ort_status = "WARN" if "CUDAExecutionProvider" in rep.onnxruntime_providers else "UNAVAILABLE"
        checks.append(
            DiagnosticCheck(
                name="onnxruntime_backend",
                status=ort_status,
                required=require_onnx_cuda,
                detail=ort_detail,
                metrics=ort_metrics,
            )
        )
    else:
        has_cpu_ep = "CPUExecutionProvider" in rep.onnxruntime_providers
        rep.onnxruntime_cuda_probe_ok = None
        rep.onnxruntime_cuda_probe_detail = "CPU-only environment; CUDAExecutionProvider probe skipped"
        checks.append(
            DiagnosticCheck(
                name="onnxruntime_backend",
                status="PASS" if has_cpu_ep else "WARN",
                required=False,
                detail=(
                    f"ONNX Runtime {rep.onnxruntime_version} ({rep.onnxruntime_package}) "
                    f"available with providers: {', '.join(rep.onnxruntime_providers) or 'none'}"
                ),
                metrics={"available_providers": rep.onnxruntime_providers},
            )
        )

    # 6. NVML read-only telemetry probe
    if require_telemetry or rep.cuda_available or rep.nvml_version is not None:
        nvml_ok, nvml_detail, nvml_metrics = probe_nvml_telemetry()
        rep.nvml_available = nvml_ok
        rep.nvml_detail = nvml_detail
        checks.append(
            DiagnosticCheck(
                name="nvml_telemetry",
                status="PASS" if nvml_ok else ("FAIL" if require_telemetry else "UNAVAILABLE"),
                required=require_telemetry,
                detail=nvml_detail,
                metrics=nvml_metrics,
            )
        )
    else:
        rep.nvml_available = False
        rep.nvml_detail = "NVML not installed and not required in CPU mode"
        checks.append(
            DiagnosticCheck(
                name="nvml_telemetry",
                status="UNAVAILABLE",
                required=False,
                detail="nvidia-ml-py not installed (optional on CPU-only hosts).",
            )
        )

    # 7. Optional dependencies summary (informational; never fails CPU doctor)
    opt_present = {
        "onnx": rep.onnx_version,
        "onnxruntime": rep.onnxruntime_version,
        "nvidia-ml-py": rep.nvml_version,
        "tensorrt": rep.tensorrt_version,
        "open_clip": rep.open_clip_version,
    }
    checks.append(
        DiagnosticCheck(
            name="optional_dependencies",
            status="PASS",
            required=False,
            detail=", ".join(f"{k}={v or 'unavailable'}" for k, v in opt_present.items()),
            metrics=opt_present,
        )
    )

    # 8. Container & build metadata
    in_ctr = bool(rep.container_runtime.get("in_container"))
    bm_avail = bool(rep.build_metadata.get("available"))
    ctr_detail = (
        f"Running inside container ({rep.container_runtime.get('runtime_indicator')}, "
        f"uid={rep.container_runtime.get('uid')}, non_root={rep.container_runtime.get('non_root')}); "
        f"build_metadata={'present' if bm_avail else 'unavailable'}"
        if in_ctr
        else f"Native host execution (uid={rep.container_runtime.get('uid')}); build_metadata={'present' if bm_avail else 'none'}"
    )
    checks.append(
        DiagnosticCheck(
            name="container_environment",
            status="PASS",
            required=False,
            detail=ctr_detail,
            metrics={
                "in_container": in_ctr,
                "image_variant": rep.build_metadata.get("image_variant"),
                "constraints_sha256": rep.build_metadata.get("constraints_sha256"),
            },
        )
    )

    # 9. Output directory writability (when explicitly requested)
    if output_dir is not None:
        rep.output_dir_checked = str(output_dir)
        writable, w_detail = probe_output_dir_writability(output_dir)
        rep.output_dir_writable = writable
        rep.output_dir_detail = w_detail
        checks.append(
            DiagnosticCheck(
                name="output_dir_writability",
                status="PASS" if writable else "FAIL",
                required=True,
                detail=w_detail,
            )
        )
    else:
        checks.append(
            DiagnosticCheck(
                name="output_dir_writability",
                status="SKIPPED",
                required=False,
                detail="No --output-dir specified.",
            )
        )

    rep.diagnostic_checks = checks
    statuses = [c.status for c in checks]
    if "FAIL" in statuses:
        rep.doctor_status = "FAIL"
    elif "WARN" in statuses:
        rep.doctor_status = "WARN"
    else:
        rep.doctor_status = "PASS"
    return rep


def format_doctor_report(report: EnvironmentReport) -> str:
    """Format environment report as a clean diagnostic summary for CLI output."""
    lines = [
        "=== Vision Inference Benchmark :: Environment Doctor ===",
        f"Overall Status  : {report.doctor_status}",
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
            f"ONNX Runtime    : {report.onnxruntime_version or 'NOT INSTALLED'} ({report.onnxruntime_package or 'none'})",
            f"ORT Providers   : {', '.join(report.onnxruntime_providers) if report.onnxruntime_providers else 'none'}",
            f"NVML Telemetry  : {report.nvml_available} ({report.nvml_detail or (report.nvml_version or 'not probed')})",
            f"TensorRT        : {report.tensorrt_version or 'NOT INSTALLED'}",
            f"torch.compile   : {report.torch_compile_supported} ({report.torch_compile_note})",
            f"open_clip       : {report.open_clip_version or 'NOT INSTALLED'}",
        ]
    )
    if report.container_runtime.get("in_container"):
        lines.append(
            f"Container       : yes ({report.container_runtime.get('runtime_indicator')}, "
            f"uid={report.container_runtime.get('uid')}, non_root={report.container_runtime.get('non_root')})"
        )
    if report.build_metadata.get("available"):
        lines.append(
            f"Image Build     : variant={report.build_metadata.get('image_variant') or 'unknown'} | "
            f"tag={report.build_metadata.get('image_tag') or 'unknown'} | "
            f"constraints_sha256={(report.build_metadata.get('constraints_sha256') or 'unknown')[:16]}"
        )
    if report.git_commit:
        lines.append(
            f"Git Commit      : {report.git_commit[:12]} (branch={report.git_branch}, status={report.git_status_note})"
        )
    else:
        lines.append(f"Git Commit      : none ({report.git_status_note})")

    if report.diagnostic_checks:
        lines.append("")
        lines.append("--- Diagnostic Checks ---")
        for chk in report.diagnostic_checks:
            req_tag = "required" if chk.required else "optional"
            lines.append(f"[{chk.status:11s}] {chk.name} ({req_tag}): {chk.detail}")
    return "\n".join(lines)
