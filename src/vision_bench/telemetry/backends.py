"""Read-only GPU telemetry backends: NVML (nvidia-ml-py), streaming nvidia-smi fallback, and CPU mock."""

from __future__ import annotations

import contextlib
import datetime
import shutil
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import psutil

from vision_bench.logging_utils import get_logger
from vision_bench.telemetry.schema import FieldSupportStatus, TelemetrySample

logger = get_logger("telemetry.backends")

# Official NVML clock-event / throttle reason bit definitions (nvmlClocksEventReason*)
_CLOCK_EVENT_BITS: list[tuple[int, str]] = [
    (0x0000000000000001, "gpu_idle"),
    (0x0000000000000002, "applications_clocks_setting"),
    (0x0000000000000004, "sw_power_cap"),
    (0x0000000000000008, "hw_slowdown"),
    (0x0000000000000010, "sync_boost"),
    (0x0000000000000020, "sw_thermal_slowdown"),
    (0x0000000000000040, "hw_thermal_slowdown"),
    (0x0000000000000080, "hw_power_brake_slowdown"),
    (0x0000000000000100, "display_clock_setting"),
]

_TELEMETRY_FIELDS = [
    "gpu_uuid",
    "device_name",
    "sm_clock_mhz",
    "graphics_clock_mhz",
    "memory_clock_mhz",
    "gpu_utilization_pct",
    "memory_utilization_pct",
    "temperature_c",
    "power_draw_w",
    "power_limit_w",
    "enforced_power_limit_w",
    "pstate",
    "clock_event_reasons",
    "vram_used_mb",
    "vram_free_mb",
    "vram_total_mb",
    "torch_allocated_mb",
    "torch_reserved_mb",
    "torch_peak_allocated_mb",
    "host_cpu_utilization_pct",
    "host_ram_available_gb",
]


def decode_clock_event_reasons(bitmask: int | None) -> list[str] | None:
    """Decode an NVML clock-event/throttle bitmask into human-readable reason tags."""
    if bitmask is None:
        return None
    if bitmask == 0:
        return ["none"]
    reasons = [name for bit, name in _CLOCK_EVENT_BITS if bitmask & bit]
    known_mask = 0
    for bit, _ in _CLOCK_EVENT_BITS:
        known_mask |= bit
    unknown_bits = bitmask & ~known_mask
    if unknown_bits:
        reasons.append(f"unknown_0x{unknown_bits:x}")
    return reasons or ["none"]


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _sample_torch_cuda_memory(device_index: int, include_torch_cuda: bool) -> tuple[float | None, float | None, float | None, str | None]:
    """Read PyTorch CUDA allocator stats without modifying or synchronizing CUDA streams."""
    if not include_torch_cuda:
        return None, None, None, "disabled_by_config"
    try:
        import torch

        if not torch.cuda.is_available():
            return None, None, None, "cuda_unavailable"
        alloc = float(torch.cuda.memory_allocated(device_index)) / (1024**2)
        res = float(torch.cuda.memory_reserved(device_index)) / (1024**2)
        peak = float(torch.cuda.max_memory_allocated(device_index)) / (1024**2)
        return alloc, res, peak, None
    except Exception as exc:
        return None, None, None, f"{type(exc).__name__}: {exc}"


def _sample_host_metrics() -> tuple[float | None, float | None]:
    """Non-blocking host CPU utilization (%) and available RAM (GiB)."""
    cpu_pct: float | None = None
    ram_avail_gb: float | None = None
    try:
        cpu_pct = float(psutil.cpu_percent(interval=None))
    except Exception:
        cpu_pct = None
    try:
        ram_avail_gb = float(psutil.virtual_memory().available) / (1024**3)
    except Exception:
        ram_avail_gb = None
    return cpu_pct, ram_avail_gb


class TelemetryBackend(ABC):
    """Abstract read-only hardware telemetry backend."""

    name: str = "abstract"

    def __init__(self, device_index: int = 0, include_torch_cuda: bool = True) -> None:
        self.device_index = int(device_index)
        self.include_torch_cuda = bool(include_torch_cuda)
        self.field_support: dict[str, FieldSupportStatus] = {
            f: FieldSupportStatus(field_name=f, supported=False, status="unavailable", reason="not_probed")
            for f in _TELEMETRY_FIELDS
        }

    def _mark_support(self, field_name: str, supported: bool, reason: str | None = None) -> None:
        self.field_support[field_name] = FieldSupportStatus(
            field_name=field_name,
            supported=supported,
            status="supported" if supported else ("unsupported" if reason and "NotSupported" in reason else "unavailable"),
            reason=reason,
        )

    @abstractmethod
    def open(self, interval_ms: float = 100.0) -> None:
        """Initialize backend resources (must support repeated open/close in the same process)."""

    @abstractmethod
    def poll(self) -> TelemetrySample:
        """Read one telemetry snapshot without modifying any device setting."""

    @abstractmethod
    def close(self) -> None:
        """Release all backend resources safely and idempotently."""


class NVMLTelemetryBackend(TelemetryBackend):
    """Primary read-only GPU telemetry backend using official nvidia-ml-py (pynvml)."""

    name = "nvml"

    def __init__(self, device_index: int = 0, include_torch_cuda: bool = True) -> None:
        super().__init__(device_index=device_index, include_torch_cuda=include_torch_cuda)
        self._pynvml: Any = None
        self._handle: Any = None
        self._initialized = False
        self._gpu_uuid: str | None = None
        self._device_name: str | None = None

    def open(self, interval_ms: float = 100.0) -> None:
        del interval_ms  # NVML polls directly on demand inside collector thread
        if self._initialized:
            return
        import pynvml  # type: ignore[import-untyped]

        pynvml.nvmlInit()
        self._pynvml = pynvml
        self._initialized = True
        try:
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        except Exception:
            self.close()
            raise

        # Prime psutil cpu_percent baseline so first real sample is meaningful
        with contextlib.suppress(Exception):
            psutil.cpu_percent(interval=None)

        # Static GPU identity fields
        self._gpu_uuid = self._safe_query(
            "gpu_uuid", lambda: self._decode_str(pynvml.nvmlDeviceGetUUID(self._handle))
        )
        self._device_name = self._safe_query(
            "device_name", lambda: self._decode_str(pynvml.nvmlDeviceGetName(self._handle))
        )

    @staticmethod
    def _decode_str(val: Any) -> str:
        return val.decode("utf-8", errors="replace") if isinstance(val, bytes) else str(val)

    def _safe_query(self, field_name: str, fn: Callable[[], Any]) -> Any:
        try:
            val = fn()
            self._mark_support(field_name, True, None)
            return val
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            self._mark_support(field_name, False, reason)
            return None

    def poll(self) -> TelemetrySample:
        if not self._initialized or self._pynvml is None or self._handle is None:
            raise RuntimeError("NVMLTelemetryBackend.poll() called before open().")

        nv = self._pynvml
        h = self._handle
        mono = time.perf_counter()
        utc = _utc_now_iso()

        sm_clk = self._safe_query("sm_clock_mhz", lambda: float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)))
        gfx_clk = self._safe_query(
            "graphics_clock_mhz", lambda: float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_GRAPHICS))
        )
        mem_clk = self._safe_query("memory_clock_mhz", lambda: float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)))

        gpu_util: float | None = None
        mem_util: float | None = None
        try:
            u = nv.nvmlDeviceGetUtilizationRates(h)
            gpu_util = float(u.gpu)
            mem_util = float(u.memory)
            self._mark_support("gpu_utilization_pct", True, None)
            self._mark_support("memory_utilization_pct", True, None)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            self._mark_support("gpu_utilization_pct", False, reason)
            self._mark_support("memory_utilization_pct", False, reason)

        temp_c = self._safe_query(
            "temperature_c", lambda: float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
        )
        power_w = self._safe_query("power_draw_w", lambda: float(nv.nvmlDeviceGetPowerUsage(h)) / 1000.0)
        power_lim_w = self._safe_query(
            "power_limit_w", lambda: float(nv.nvmlDeviceGetPowerManagementLimit(h)) / 1000.0
        )
        enforced_lim_w = self._safe_query(
            "enforced_power_limit_w",
            lambda: float(nv.nvmlDeviceGetEnforcedPowerLimit(h)) / 1000.0,
        )
        pstate_raw = self._safe_query("pstate", lambda: int(nv.nvmlDeviceGetPerformanceState(h)))
        pstate = f"P{pstate_raw}" if pstate_raw is not None else None

        # Prefer newer nvmlDeviceGetCurrentClocksEventReasons; fall back to legacy ThrottleReasons API
        bitmask: int | None = None
        if hasattr(nv, "nvmlDeviceGetCurrentClocksEventReasons"):
            bitmask = self._safe_query(
                "clock_event_reasons", lambda: int(nv.nvmlDeviceGetCurrentClocksEventReasons(h))
            )
        elif hasattr(nv, "nvmlDeviceGetCurrentClocksThrottleReasons"):
            bitmask = self._safe_query(
                "clock_event_reasons", lambda: int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h))
            )
        else:
            self._mark_support("clock_event_reasons", False, "nvml_api_unavailable")
        reasons = decode_clock_event_reasons(bitmask)

        vram_used: float | None = None
        vram_free: float | None = None
        vram_total: float | None = None
        try:
            mi = nv.nvmlDeviceGetMemoryInfo(h)
            vram_used = float(mi.used) / (1024**2)
            vram_free = float(mi.free) / (1024**2)
            vram_total = float(mi.total) / (1024**2)
            self._mark_support("vram_used_mb", True, None)
            self._mark_support("vram_free_mb", True, None)
            self._mark_support("vram_total_mb", True, None)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            self._mark_support("vram_used_mb", False, reason)
            self._mark_support("vram_free_mb", False, reason)
            self._mark_support("vram_total_mb", False, reason)

        t_alloc, t_res, t_peak, t_err = _sample_torch_cuda_memory(self.device_index, self.include_torch_cuda)
        for fname, val in (
            ("torch_allocated_mb", t_alloc),
            ("torch_reserved_mb", t_res),
            ("torch_peak_allocated_mb", t_peak),
        ):
            self._mark_support(fname, val is not None, t_err if val is None else None)

        cpu_pct, ram_gb = _sample_host_metrics()
        self._mark_support("host_cpu_utilization_pct", cpu_pct is not None, None if cpu_pct is not None else "psutil_unavailable")
        self._mark_support("host_ram_available_gb", ram_gb is not None, None if ram_gb is not None else "psutil_unavailable")

        return TelemetrySample(
            monotonic_ts=mono,
            utc_ts=utc,
            device_index=self.device_index,
            gpu_uuid=self._gpu_uuid,
            device_name=self._device_name,
            sm_clock_mhz=sm_clk,
            graphics_clock_mhz=gfx_clk,
            memory_clock_mhz=mem_clk,
            gpu_utilization_pct=gpu_util,
            memory_utilization_pct=mem_util,
            temperature_c=temp_c,
            power_draw_w=power_w,
            power_limit_w=power_lim_w,
            enforced_power_limit_w=enforced_lim_w,
            pstate=pstate,
            clock_event_reasons_bitmask=bitmask,
            clock_event_reasons=reasons,
            vram_used_mb=vram_used,
            vram_free_mb=vram_free,
            vram_total_mb=vram_total,
            torch_allocated_mb=t_alloc,
            torch_reserved_mb=t_res,
            torch_peak_allocated_mb=t_peak,
            host_cpu_utilization_pct=cpu_pct,
            host_ram_available_gb=ram_gb,
        )

    def close(self) -> None:
        if self._initialized and self._pynvml is not None:
            with contextlib.suppress(Exception):
                self._pynvml.nvmlShutdown()
        self._initialized = False
        self._handle = None


class NvidiaSmiTelemetryBackend(TelemetryBackend):
    """Compatibility fallback using a single persistent streaming `nvidia-smi --loop-ms` process.

    Never spawns per-batch subprocesses on the timed inference path.
    """

    name = "nvidia_smi"

    _QUERY_FIELDS = [
        "uuid",
        "name",
        "clocks.current.sm",
        "clocks.current.graphics",
        "clocks.current.memory",
        "utilization.gpu",
        "utilization.memory",
        "temperature.gpu",
        "power.draw",
        "power.limit",
        "enforced.power.limit",
        "pstate",
        "clocks_event_reasons.active",
        "memory.used",
        "memory.free",
        "memory.total",
    ]

    def __init__(self, device_index: int = 0, include_torch_cuda: bool = True) -> None:
        super().__init__(device_index=device_index, include_torch_cuda=include_torch_cuda)
        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest_row: list[str] | None = None
        self._stop_evt = threading.Event()

    def open(self, interval_ms: float = 100.0) -> None:
        if self._proc is not None:
            return
        exe = shutil.which("nvidia-smi")
        if exe is None:
            raise RuntimeError("nvidia-smi executable not found in PATH.")

        loop_ms = max(50, int(round(interval_ms)))
        cmd = [
            exe,
            f"--id={self.device_index}",
            f"--query-gpu={','.join(self._QUERY_FIELDS)}",
            "--format=csv,noheader,nounits",
            f"--loop-ms={loop_ms}",
        ]
        self._stop_evt.clear()
        self._latest_row = None
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        with contextlib.suppress(Exception):
            psutil.cpu_percent(interval=None)

        def _reader() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            for line in self._proc.stdout:
                if self._stop_evt.is_set():
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                parts = [tok.strip() for tok in stripped.split(",")]
                if len(parts) == len(self._QUERY_FIELDS):
                    with self._lock:
                        self._latest_row = parts

        self._reader_thread = threading.Thread(target=_reader, name="vision_bench_smi_reader", daemon=True)
        self._reader_thread.start()

        # Wait briefly for initial row so first poll has real data
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            with self._lock:
                if self._latest_row is not None:
                    break
            time.sleep(0.02)

    def _parse_float(self, field_name: str, token: str) -> float | None:
        low = token.strip().lower()
        if not low or "n/a" in low or "not supported" in low:
            self._mark_support(field_name, False, f"nvidia_smi_NotSupported: {token}")
            return None
        try:
            val = float(low.split()[0])
            self._mark_support(field_name, True, None)
            return val
        except Exception as exc:
            self._mark_support(field_name, False, f"parse_error: {exc}")
            return None

    def _parse_str(self, field_name: str, token: str) -> str | None:
        low = token.strip().lower()
        if not low or "n/a" in low or "not supported" in low:
            self._mark_support(field_name, False, f"nvidia_smi_NotSupported: {token}")
            return None
        self._mark_support(field_name, True, None)
        return token.strip()

    def _parse_bitmask(self, token: str) -> tuple[int | None, list[str] | None]:
        low = token.strip().lower()
        if not low or "n/a" in low or "not supported" in low:
            self._mark_support("clock_event_reasons", False, f"nvidia_smi_NotSupported: {token}")
            return None, None
        try:
            mask = int(low, 16) if low.startswith("0x") else int(low)
            self._mark_support("clock_event_reasons", True, None)
            return mask, decode_clock_event_reasons(mask)
        except Exception as exc:
            self._mark_support("clock_event_reasons", False, f"parse_error: {exc}")
            return None, None

    def poll(self) -> TelemetrySample:
        mono = time.perf_counter()
        utc = _utc_now_iso()
        with self._lock:
            row = list(self._latest_row) if self._latest_row is not None else None

        t_alloc, t_res, t_peak, t_err = _sample_torch_cuda_memory(self.device_index, self.include_torch_cuda)
        for fname, val in (
            ("torch_allocated_mb", t_alloc),
            ("torch_reserved_mb", t_res),
            ("torch_peak_allocated_mb", t_peak),
        ):
            self._mark_support(fname, val is not None, t_err if val is None else None)

        cpu_pct, ram_gb = _sample_host_metrics()
        self._mark_support("host_cpu_utilization_pct", cpu_pct is not None, None if cpu_pct is not None else "psutil_unavailable")
        self._mark_support("host_ram_available_gb", ram_gb is not None, None if ram_gb is not None else "psutil_unavailable")

        if row is None:
            return TelemetrySample(
                monotonic_ts=mono,
                utc_ts=utc,
                device_index=self.device_index,
                torch_allocated_mb=t_alloc,
                torch_reserved_mb=t_res,
                torch_peak_allocated_mb=t_peak,
                host_cpu_utilization_pct=cpu_pct,
                host_ram_available_gb=ram_gb,
            )

        bitmask, reasons = self._parse_bitmask(row[12])
        return TelemetrySample(
            monotonic_ts=mono,
            utc_ts=utc,
            device_index=self.device_index,
            gpu_uuid=self._parse_str("gpu_uuid", row[0]),
            device_name=self._parse_str("device_name", row[1]),
            sm_clock_mhz=self._parse_float("sm_clock_mhz", row[2]),
            graphics_clock_mhz=self._parse_float("graphics_clock_mhz", row[3]),
            memory_clock_mhz=self._parse_float("memory_clock_mhz", row[4]),
            gpu_utilization_pct=self._parse_float("gpu_utilization_pct", row[5]),
            memory_utilization_pct=self._parse_float("memory_utilization_pct", row[6]),
            temperature_c=self._parse_float("temperature_c", row[7]),
            power_draw_w=self._parse_float("power_draw_w", row[8]),
            power_limit_w=self._parse_float("power_limit_w", row[9]),
            enforced_power_limit_w=self._parse_float("enforced_power_limit_w", row[10]),
            pstate=self._parse_str("pstate", row[11]),
            clock_event_reasons_bitmask=bitmask,
            clock_event_reasons=reasons,
            vram_used_mb=self._parse_float("vram_used_mb", row[13]),
            vram_free_mb=self._parse_float("vram_free_mb", row[14]),
            vram_total_mb=self._parse_float("vram_total_mb", row[15]),
            torch_allocated_mb=t_alloc,
            torch_reserved_mb=t_res,
            torch_peak_allocated_mb=t_peak,
            host_cpu_utilization_pct=cpu_pct,
            host_ram_available_gb=ram_gb,
        )

    def close(self) -> None:
        self._stop_evt.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                with contextlib.suppress(Exception):
                    proc.kill()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.5)
        self._reader_thread = None


class MockTelemetryBackend(TelemetryBackend):
    """Deterministic GPU-free mock backend for CPU unit tests and synthetic fault injection."""

    name = "mock"

    def __init__(
        self,
        device_index: int = 0,
        unsupported_fields: set[str] | None = None,
        sample_fn: Callable[[int], dict[str, Any]] | None = None,
        fail_on_poll_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index, include_torch_cuda=False)
        self.unsupported_fields = set(unsupported_fields or {"power_limit_w"})
        self.sample_fn = sample_fn
        self.fail_on_poll_index = fail_on_poll_index
        self.open_count = 0
        self.close_count = 0
        self._poll_idx = 0
        self._is_open = False

    def open(self, interval_ms: float = 100.0) -> None:
        del interval_ms
        self._is_open = True
        self.open_count += 1
        self._poll_idx = 0

    def poll(self) -> TelemetrySample:
        if not self._is_open:
            raise RuntimeError("MockTelemetryBackend.poll() called before open().")
        idx = self._poll_idx
        self._poll_idx += 1
        if self.fail_on_poll_index is not None and idx == self.fail_on_poll_index:
            raise RuntimeError(f"Injected mock telemetry poll error at sample {idx}")

        overrides = self.sample_fn(idx) if self.sample_fn is not None else {}
        base: dict[str, Any] = {
            "gpu_uuid": "GPU-MOCK-0000",
            "device_name": "Mock Laptop GPU",
            "sm_clock_mhz": 2100.0,
            "graphics_clock_mhz": 2100.0,
            "memory_clock_mhz": 8000.0,
            "gpu_utilization_pct": 85.0,
            "memory_utilization_pct": 42.0,
            "temperature_c": 62.0 + 0.1 * idx,
            "power_draw_w": 75.0,
            "power_limit_w": None,
            "enforced_power_limit_w": 115.0,
            "pstate": "P0",
            "clock_event_reasons_bitmask": 0x4,
            "clock_event_reasons": ["sw_power_cap"],
            "vram_used_mb": 1400.0,
            "vram_free_mb": 6788.0,
            "vram_total_mb": 8188.0,
            "torch_allocated_mb": 1050.0,
            "torch_reserved_mb": 1220.0,
            "torch_peak_allocated_mb": 1055.0,
            "host_cpu_utilization_pct": 18.5,
            "host_ram_available_gb": 6.2,
        }
        base.update(overrides)

        for field_name in self.unsupported_fields:
            if field_name in base:
                base[field_name] = None
            if field_name == "clock_event_reasons":
                base["clock_event_reasons_bitmask"] = None
            self._mark_support(field_name, False, "NVMLError_NotSupported: mock unsupported field")

        for field_name in _TELEMETRY_FIELDS:
            if field_name not in self.unsupported_fields:
                supported = base.get(field_name) is not None
                self._mark_support(field_name, supported, None if supported else "unavailable")

        return TelemetrySample(
            monotonic_ts=time.perf_counter(),
            utc_ts=_utc_now_iso(),
            device_index=self.device_index,
            **base,
        )

    def close(self) -> None:
        if self._is_open:
            self._is_open = False
            self.close_count += 1


def create_telemetry_backend(
    backend: str = "auto",
    *,
    device_index: int = 0,
    include_torch_cuda: bool = True,
) -> TelemetryBackend:
    """Instantiate a read-only telemetry backend (`auto`, `nvml`, `nvidia_smi`, or `mock`)."""
    mode = backend.lower().strip()
    if mode == "mock":
        return MockTelemetryBackend(device_index=device_index)
    if mode == "nvml":
        return NVMLTelemetryBackend(device_index=device_index, include_torch_cuda=include_torch_cuda)
    if mode == "nvidia_smi":
        return NvidiaSmiTelemetryBackend(device_index=device_index, include_torch_cuda=include_torch_cuda)
    if mode != "auto":
        raise ValueError(f"Unknown telemetry backend '{backend}'. Expected auto|nvml|nvidia_smi|mock.")

    # Prefer official nvidia-ml-py (NVML) when available and usable
    try:
        cand = NVMLTelemetryBackend(device_index=device_index, include_torch_cuda=include_torch_cuda)
        cand.open()
        cand.close()
        return cand
    except Exception as exc:
        logger.warning("NVML telemetry unavailable (%s); falling back to streaming nvidia-smi.", exc)

    if shutil.which("nvidia-smi") is not None:
        return NvidiaSmiTelemetryBackend(device_index=device_index, include_torch_cuda=include_torch_cuda)

    raise RuntimeError("No GPU telemetry backend available (neither nvidia-ml-py/NVML nor nvidia-smi).")
