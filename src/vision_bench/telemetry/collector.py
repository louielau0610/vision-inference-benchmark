"""Background monotonic-aligned GPU/host telemetry collector with lifecycle safety."""

from __future__ import annotations

import atexit
import contextlib
import threading
import time
from typing import Any

import numpy as np

from vision_bench.logging_utils import get_logger
from vision_bench.telemetry.backends import TelemetryBackend
from vision_bench.telemetry.schema import (
    TelemetrySample,
    TelemetrySessionSummary,
    TelemetryWindowSummary,
)

logger = get_logger("telemetry.collector")


def _safe_mean(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return float(np.mean(clean)) if clean else None


def _safe_min(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return float(np.min(clean)) if clean else None


def _safe_max(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return float(np.max(clean)) if clean else None


class TelemetryCollector:
    """Thread-based read-only background telemetry sampler aligned by monotonic timestamps.

    Supports repeated start()/stop() cycles within a single process, context-manager usage,
    and guaranteed resource cleanup on abnormal termination.
    """

    def __init__(
        self,
        backend: TelemetryBackend,
        interval_ms: float = 100.0,
    ) -> None:
        if interval_ms <= 0:
            raise ValueError(f"interval_ms must be > 0, got {interval_ms}")
        self.backend = backend
        self.interval_ms = float(interval_ms)
        self._interval_s = self.interval_ms / 1000.0

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False

        self._samples: list[TelemetrySample] = []
        self._errors: list[str] = []
        self._start_mono: float = 0.0
        self._end_mono: float = 0.0
        self._atexit_registered = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def samples(self) -> list[TelemetrySample]:
        with self._lock:
            return list(self._samples)

    def _atexit_cleanup(self) -> None:
        try:
            if self._running:
                self.stop()
        except Exception:
            pass

    def start(self) -> None:
        """Start background sampling (resets sample buffer for this session)."""
        if self._running:
            raise RuntimeError("TelemetryCollector is already running. Call stop() first.")

        with self._lock:
            self._samples = []
            self._errors = []

        self._stop_event.clear()
        self.backend.open(interval_ms=self.interval_ms)
        self._start_mono = time.perf_counter()
        self._end_mono = self._start_mono
        self._running = True

        if not self._atexit_registered:
            atexit.register(self._atexit_cleanup)
            self._atexit_registered = True

        # Take an immediate initial sample synchronously so t0 is always covered
        self._poll_once()

        self._thread = threading.Thread(
            target=self._loop,
            name=f"vision_bench_telemetry_{self.backend.name}",
            daemon=True,
        )
        self._thread.start()

    def _poll_once(self) -> None:
        try:
            sample = self.backend.poll()
            with self._lock:
                self._samples.append(sample)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self._errors.append(msg)
            logger.debug("Telemetry poll error (non-fatal): %s", msg)

    def _loop(self) -> None:
        next_tick = time.perf_counter() + self._interval_s
        while not self._stop_event.is_set():
            wait_s = next_tick - time.perf_counter()
            if wait_s > 0:
                if self._stop_event.wait(timeout=wait_s):
                    break
            else:
                # If a poll overran, resync cleanly without tight spin
                next_tick = time.perf_counter()
            self._poll_once()
            next_tick += self._interval_s

    def stop(self) -> TelemetrySessionSummary:
        """Stop background sampling, release backend resources, and return session summary."""
        if self._running:
            self._stop_event.set()
            thread = self._thread
            self._thread = None
            if thread is not None and thread.is_alive():
                thread.join(timeout=max(2.0, self._interval_s * 5.0))
            # Capture one final boundary sample before closing backend
            self._poll_once()
            self._end_mono = time.perf_counter()
            try:
                self.backend.close()
            finally:
                self._running = False
        else:
            # Idempotent cleanup if called after failed start or twice
            with contextlib.suppress(Exception):
                self.backend.close()
        return self.summarize_session()

    def __enter__(self) -> TelemetryCollector:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def summarize_session(self) -> TelemetrySessionSummary:
        """Compute achieved sampling rate, interval distribution, gaps, and field support matrix."""
        with self._lock:
            samples = list(self._samples)
            errors = list(self._errors)

        duration_s = max(0.0, self._end_mono - self._start_mono)
        n = len(samples)
        effective_hz = (n / duration_s) if duration_s > 1e-9 else 0.0

        mean_int: float | None = None
        p95_int: float | None = None
        max_gap: float | None = None
        gap_gt_2x = 0
        if n >= 2:
            ts = np.array([s.monotonic_ts for s in samples], dtype=np.float64)
            diffs_ms = np.diff(ts) * 1000.0
            mean_int = float(np.mean(diffs_ms))
            p95_int = float(np.percentile(diffs_ms, 95))
            max_gap = float(np.max(diffs_ms))
            gap_gt_2x = int(np.sum(diffs_ms > (2.0 * self.interval_ms)))

        gpu_uuid = next((s.gpu_uuid for s in samples if s.gpu_uuid is not None), None)
        device_name = next((s.device_name for s in samples if s.device_name is not None), None)
        field_support = {k: v.to_dict() for k, v in sorted(self.backend.field_support.items())}

        return TelemetrySessionSummary(
            backend_name=self.backend.name,
            device_index=self.backend.device_index,
            gpu_uuid=gpu_uuid,
            device_name=device_name,
            requested_interval_ms=self.interval_ms,
            start_mono=self._start_mono,
            end_mono=self._end_mono,
            duration_s=duration_s,
            num_samples=n,
            effective_hz=effective_hz,
            mean_interval_ms=mean_int,
            p95_interval_ms=p95_int,
            max_gap_ms=max_gap,
            gap_count_gt_2x=gap_gt_2x,
            errors_recorded=errors,
            field_support=field_support,
        )

    def slice_window(
        self,
        start_mono: float,
        end_mono: float,
        *,
        allow_nearest_fallback: bool = True,
    ) -> TelemetryWindowSummary:
        """Align telemetry samples to a [start_mono, end_mono] execution interval."""
        with self._lock:
            all_samples = list(self._samples)

        in_win = [s for s in all_samples if start_mono <= s.monotonic_ts <= end_mono]
        used_fallback = False
        coverage_ok = len(in_win) > 0

        if not in_win and allow_nearest_fallback and all_samples:
            mid = 0.5 * (start_mono + end_mono)
            nearest = min(all_samples, key=lambda s: abs(s.monotonic_ts - mid))
            # Only use nearest sample if within 2x sampling interval of window boundary
            dist_ms = min(abs(nearest.monotonic_ts - start_mono), abs(nearest.monotonic_ts - end_mono)) * 1000.0
            if dist_ms <= max(250.0, 2.5 * self.interval_ms):
                in_win = [nearest]
                used_fallback = True

        pstates = sorted({s.pstate for s in in_win if s.pstate is not None})
        reasons: set[str] = set()
        for s in in_win:
            if s.clock_event_reasons:
                reasons.update(s.clock_event_reasons)

        return TelemetryWindowSummary(
            start_mono=start_mono,
            end_mono=end_mono,
            duration_ms=max(0.0, (end_mono - start_mono) * 1000.0),
            num_samples=len(in_win) if coverage_ok else 0,
            used_nearest_fallback=used_fallback,
            coverage_ok=coverage_ok,
            sm_clock_mhz_mean=_safe_mean([s.sm_clock_mhz for s in in_win]),
            sm_clock_mhz_min=_safe_min([s.sm_clock_mhz for s in in_win]),
            sm_clock_mhz_max=_safe_max([s.sm_clock_mhz for s in in_win]),
            graphics_clock_mhz_mean=_safe_mean([s.graphics_clock_mhz for s in in_win]),
            memory_clock_mhz_mean=_safe_mean([s.memory_clock_mhz for s in in_win]),
            gpu_utilization_pct_mean=_safe_mean([s.gpu_utilization_pct for s in in_win]),
            memory_utilization_pct_mean=_safe_mean([s.memory_utilization_pct for s in in_win]),
            temperature_c_mean=_safe_mean([s.temperature_c for s in in_win]),
            temperature_c_max=_safe_max([s.temperature_c for s in in_win]),
            power_draw_w_mean=_safe_mean([s.power_draw_w for s in in_win]),
            power_draw_w_max=_safe_max([s.power_draw_w for s in in_win]),
            power_limit_w_mean=_safe_mean([s.power_limit_w for s in in_win]),
            enforced_power_limit_w_mean=_safe_mean([s.enforced_power_limit_w for s in in_win]),
            vram_used_mb_max=_safe_max([s.vram_used_mb for s in in_win]),
            vram_free_mb_min=_safe_min([s.vram_free_mb for s in in_win]),
            torch_allocated_mb_max=_safe_max([s.torch_allocated_mb for s in in_win]),
            torch_reserved_mb_max=_safe_max([s.torch_reserved_mb for s in in_win]),
            torch_peak_allocated_mb_max=_safe_max([s.torch_peak_allocated_mb for s in in_win]),
            host_cpu_utilization_pct_mean=_safe_mean([s.host_cpu_utilization_pct for s in in_win]),
            host_ram_available_gb_min=_safe_min([s.host_ram_available_gb for s in in_win]),
            pstates_observed=pstates,
            clock_event_reasons_observed=sorted(reasons),
        )
