"""Background monotonic-aligned GPU/host telemetry collector with lifecycle safety."""

from __future__ import annotations

import atexit
import contextlib
import threading
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from vision_bench.logging_utils import get_logger
from vision_bench.telemetry.backends import TelemetryBackend
from vision_bench.telemetry.schema import (
    TELEMETRY_WINDOW_BOUNDARY,
    TelemetryCompletenessAudit,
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


def _sample_field(sample: TelemetrySample | dict[str, Any], name: str) -> Any:
    if isinstance(sample, dict):
        return sample.get(name)
    return getattr(sample, name)


def slice_telemetry_window(
    samples: Sequence[TelemetrySample | dict[str, Any]],
    start_mono: float,
    end_mono: float,
    *,
    interval_ms: float = 100.0,
    allow_nearest_fallback: bool = True,
) -> TelemetryWindowSummary:
    """Align telemetry samples to a canonical closed interval `[start_mono, end_mono]`.

    Shared single source of truth used by online preview slicing, post-stop trial window
    finalization, and offline read-only realignment audits so boundary semantics can never diverge.
    """
    if interval_ms <= 0:
        raise ValueError(f"interval_ms must be > 0, got {interval_ms}")

    valid_samples = [s for s in samples if _sample_field(s, "monotonic_ts") is not None]
    duration_s = max(0.0, end_mono - start_mono)
    duration_ms = duration_s * 1000.0
    expected_samples = max(1.0, duration_ms / interval_ms) if duration_ms > 0 else 1.0

    # Canonical closed-interval boundary: start_mono <= monotonic_ts <= end_mono
    in_win = [
        s
        for s in valid_samples
        if start_mono <= float(_sample_field(s, "monotonic_ts")) <= end_mono
    ]
    used_fallback = False
    has_in_window = len(in_win) > 0
    coverage_ok = has_in_window

    if not in_win and allow_nearest_fallback and valid_samples:
        mid = 0.5 * (start_mono + end_mono)
        nearest = min(valid_samples, key=lambda s: abs(float(_sample_field(s, "monotonic_ts")) - mid))
        nearest_ts = float(_sample_field(nearest, "monotonic_ts"))
        dist_ms = min(abs(nearest_ts - start_mono), abs(nearest_ts - end_mono)) * 1000.0
        if dist_ms <= max(250.0, 2.5 * interval_ms):
            in_win = [nearest]
            used_fallback = True

    n_in_win = len(in_win) if has_in_window else 0
    sample_cov_ratio = min(1.0, n_in_win / expected_samples) if has_in_window else 0.0
    temporal_span_ratio = 0.0
    max_internal_gap_ms: float | None = None
    if has_in_window:
        win_ts = sorted(float(_sample_field(s, "monotonic_ts")) for s in in_win)
        if len(win_ts) >= 2 and duration_s > 1e-9:
            temporal_span_ratio = min(1.0, max(0.0, (win_ts[-1] - win_ts[0]) / duration_s))
        elif len(win_ts) == 1 and duration_ms <= interval_ms:
            temporal_span_ratio = 1.0
        boundaries = [start_mono, *win_ts, end_mono]
        gaps_ms = [
            max(0.0, (boundaries[i + 1] - boundaries[i]) * 1000.0)
            for i in range(len(boundaries) - 1)
        ]
        max_internal_gap_ms = float(max(gaps_ms)) if gaps_ms else None

    if has_in_window and sample_cov_ratio >= 0.70:
        cov_quality = "full"
    elif has_in_window:
        cov_quality = "partial"
    elif used_fallback:
        cov_quality = "nearest_fallback_only"
    else:
        cov_quality = "missing"

    pstates = sorted({_sample_field(s, "pstate") for s in in_win if _sample_field(s, "pstate") is not None})
    reasons: set[str] = set()
    for s in in_win:
        s_reasons = _sample_field(s, "clock_event_reasons")
        if s_reasons:
            reasons.update(s_reasons)

    return TelemetryWindowSummary(
        start_mono=start_mono,
        end_mono=end_mono,
        duration_ms=duration_ms,
        num_samples=n_in_win,
        used_nearest_fallback=used_fallback,
        coverage_ok=coverage_ok,
        has_in_window_sample=has_in_window,
        expected_samples=round(expected_samples, 3),
        sample_coverage_ratio=round(sample_cov_ratio, 4),
        temporal_span_coverage_ratio=round(temporal_span_ratio, 4),
        max_internal_gap_ms=round(max_internal_gap_ms, 3) if max_internal_gap_ms is not None else None,
        coverage_quality=cov_quality,
        sm_clock_mhz_mean=_safe_mean([_sample_field(s, "sm_clock_mhz") for s in in_win]),
        sm_clock_mhz_min=_safe_min([_sample_field(s, "sm_clock_mhz") for s in in_win]),
        sm_clock_mhz_max=_safe_max([_sample_field(s, "sm_clock_mhz") for s in in_win]),
        graphics_clock_mhz_mean=_safe_mean([_sample_field(s, "graphics_clock_mhz") for s in in_win]),
        memory_clock_mhz_mean=_safe_mean([_sample_field(s, "memory_clock_mhz") for s in in_win]),
        gpu_utilization_pct_mean=_safe_mean([_sample_field(s, "gpu_utilization_pct") for s in in_win]),
        memory_utilization_pct_mean=_safe_mean([_sample_field(s, "memory_utilization_pct") for s in in_win]),
        temperature_c_mean=_safe_mean([_sample_field(s, "temperature_c") for s in in_win]),
        temperature_c_max=_safe_max([_sample_field(s, "temperature_c") for s in in_win]),
        power_draw_w_mean=_safe_mean([_sample_field(s, "power_draw_w") for s in in_win]),
        power_draw_w_max=_safe_max([_sample_field(s, "power_draw_w") for s in in_win]),
        power_limit_w_mean=_safe_mean([_sample_field(s, "power_limit_w") for s in in_win]),
        enforced_power_limit_w_mean=_safe_mean([_sample_field(s, "enforced_power_limit_w") for s in in_win]),
        vram_used_mb_max=_safe_max([_sample_field(s, "vram_used_mb") for s in in_win]),
        vram_free_mb_min=_safe_min([_sample_field(s, "vram_free_mb") for s in in_win]),
        torch_allocated_mb_max=_safe_max([_sample_field(s, "torch_allocated_mb") for s in in_win]),
        torch_reserved_mb_max=_safe_max([_sample_field(s, "torch_reserved_mb") for s in in_win]),
        torch_peak_allocated_mb_max=_safe_max([_sample_field(s, "torch_peak_allocated_mb") for s in in_win]),
        host_cpu_utilization_pct_mean=_safe_mean([_sample_field(s, "host_cpu_utilization_pct") for s in in_win]),
        host_ram_available_gb_min=_safe_min([_sample_field(s, "host_ram_available_gb") for s in in_win]),
        pstates_observed=pstates,
        clock_event_reasons_observed=sorted(reasons),
        window_boundary=TELEMETRY_WINDOW_BOUNDARY,
    )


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
        """Align telemetry samples to a `[start_mono, end_mono]` execution interval.

        Uses the shared canonical closed-interval rule (`start_mono <= monotonic_ts <= end_mono`).
        For authoritative post-run trial records, call `stop()` followed by
        `finalize_trial_windows()` so in-flight background polls cannot be missed.
        """
        with self._lock:
            all_samples = list(self._samples)

        return slice_telemetry_window(
            all_samples,
            start_mono,
            end_mono,
            interval_ms=self.interval_ms,
            allow_nearest_fallback=allow_nearest_fallback,
        )

    def finalize_trial_windows(
        self,
        trials: Sequence[dict[str, Any]],
        *,
        allow_nearest_fallback: bool = True,
    ) -> list[dict[str, Any]]:
        """Recompute all trial telemetry summaries from the immutable post-stop sample set.

        Must be called only after `stop()` has joined the background polling thread so that
        every sample whose timestamp falls within `[start_mono, end_mono]` is already flushed.
        """
        if self._running:
            raise RuntimeError(
                "TelemetryCollector must be stopped before finalizing trial windows; call stop() first."
            )

        final_samples = tuple(self.samples)
        out: list[dict[str, Any]] = []
        for tr in trials:
            s_mono = tr.get("start_mono")
            e_mono = tr.get("end_mono")
            if s_mono is not None and e_mono is not None:
                win = slice_telemetry_window(
                    final_samples,
                    float(s_mono),
                    float(e_mono),
                    interval_ms=self.interval_ms,
                    allow_nearest_fallback=allow_nearest_fallback,
                )
                tr["telemetry"] = win.to_dict()
            out.append(tr)
        return out


def audit_trial_telemetry_alignment(
    trials: Sequence[dict[str, Any]],
    raw_samples: Sequence[TelemetrySample | dict[str, Any]],
    *,
    interval_ms: float = 100.0,
    allow_nearest_fallback: bool = True,
    float_tol: float = 1e-6,
) -> dict[str, Any]:
    """Read-only audit checking stored per-trial telemetry summaries against raw sample timestamps.

    Never mutates `trials` or `raw_samples`. Uses the exact canonical closed-interval window
    rule (`start_mono <= monotonic_ts <= end_mono`) shared with `finalize_trial_windows()`.
    """
    exact_fields = ("num_samples", "used_nearest_fallback", "coverage_ok", "has_in_window_sample")
    float_fields = (
        "sm_clock_mhz_mean",
        "sm_clock_mhz_min",
        "sm_clock_mhz_max",
        "power_draw_w_mean",
        "power_draw_w_max",
        "temperature_c_mean",
        "temperature_c_max",
        "vram_used_mb_max",
        "vram_free_mb_min",
    )
    list_fields = ("pstates_observed", "clock_event_reasons_observed")

    checked = 0
    mismatches: list[dict[str, Any]] = []

    for idx, tr in enumerate(trials):
        stored = tr.get("telemetry")
        s_mono = tr.get("start_mono")
        e_mono = tr.get("end_mono")
        if not isinstance(stored, dict) or s_mono is None or e_mono is None:
            continue

        checked += 1
        s_f = float(s_mono)
        e_f = float(e_mono)
        realigned = slice_telemetry_window(
            raw_samples,
            s_f,
            e_f,
            interval_ms=interval_ms,
            allow_nearest_fallback=allow_nearest_fallback,
        ).to_dict()

        field_diffs: dict[str, dict[str, Any]] = {}
        for fk in exact_fields:
            if fk not in stored:
                continue
            if stored[fk] != realigned[fk]:
                field_diffs[fk] = {"stored": stored[fk], "realigned": realigned[fk]}

        for fk in float_fields:
            if fk not in stored:
                continue
            v_s = stored[fk]
            v_r = realigned[fk]
            if v_s is None and v_r is None:
                continue
            if (v_s is None) != (v_r is None) or abs(float(v_s) - float(v_r)) > float_tol:
                field_diffs[fk] = {"stored": v_s, "realigned": v_r}

        for fk in list_fields:
            if fk not in stored:
                continue
            if sorted(stored[fk] or []) != sorted(realigned[fk] or []):
                field_diffs[fk] = {"stored": stored[fk], "realigned": realigned[fk]}

        if field_diffs:
            win_ts = sorted(
                float(_sample_field(s, "monotonic_ts"))
                for s in raw_samples
                if _sample_field(s, "monotonic_ts") is not None
                and s_f <= float(_sample_field(s, "monotonic_ts")) <= e_f
            )
            last_ts_delta_ms = ((e_f - win_ts[-1]) * 1000.0) if win_ts else None
            mismatches.append(
                {
                    "trial_list_index": idx,
                    "session_id": tr.get("session_id"),
                    "label": tr.get("condition")
                    or tr.get("policy")
                    or tr.get("method_label")
                    or tr.get("substudy"),
                    "trial_index": tr.get("trial_index"),
                    "start_mono": s_f,
                    "end_mono": e_f,
                    "stored_num_samples": stored.get("num_samples"),
                    "realigned_num_samples": realigned["num_samples"],
                    "last_in_window_sample_before_end_ms": (
                        round(last_ts_delta_ms, 4) if last_ts_delta_ms is not None else None
                    ),
                    "field_diffs": field_diffs,
                }
            )

    return {
        "window_boundary": TELEMETRY_WINDOW_BOUNDARY,
        "interval_ms": float(interval_ms),
        "num_trials_checked": checked,
        "num_mismatches": len(mismatches),
        "all_aligned": len(mismatches) == 0,
        "mismatches": mismatches,
    }


def audit_telemetry_completeness(
    session_summary: TelemetrySessionSummary | dict[str, Any] | None,
    window_summaries: list[TelemetryWindowSummary | dict[str, Any]] | None = None,
) -> TelemetryCompletenessAudit:
    """Compute structured telemetry completeness diagnostics for a capture session."""
    if session_summary is None:
        return TelemetryCompletenessAudit(
            expected_sample_count=0.0,
            actual_sample_count=0,
            effective_sampling_hz=0.0,
            max_gap_ms=None,
            num_windows_evaluated=len(window_summaries or []),
            window_presence_ratio=None,
            mean_sample_coverage_ratio=None,
            mean_temporal_span_coverage_ratio=None,
            nearest_fallback_usage_count=0,
            unavailable_hardware_fields={"telemetry": "disabled_or_unavailable"},
        )

    s_dict = session_summary if isinstance(session_summary, dict) else session_summary.to_dict()
    duration_s = float(s_dict.get("duration_s", 0.0) or 0.0)
    interval_ms = float(s_dict.get("requested_interval_ms", 100.0) or 100.0)
    expected_n = max(1.0, (duration_s * 1000.0) / interval_ms + 1.0) if duration_s > 0 else 1.0
    actual_n = int(s_dict.get("num_samples", 0) or 0)
    eff_hz = float(s_dict.get("effective_hz", 0.0) or 0.0)
    max_gap = s_dict.get("max_gap_ms")

    unavailable: dict[str, str] = {}
    for fname, finfo in sorted((s_dict.get("field_support") or {}).items()):
        if isinstance(finfo, dict) and not finfo.get("supported", True):
            unavailable[fname] = str(finfo.get("reason") or finfo.get("status") or "unsupported")

    wins = [w if isinstance(w, dict) else w.to_dict() for w in (window_summaries or []) if w is not None]
    if wins:
        pres_cnt = sum(1 for w in wins if w.get("has_in_window_sample", w.get("coverage_ok", False)))
        fb_cnt = sum(1 for w in wins if w.get("used_nearest_fallback", False))
        cov_ratios = [
            float(w["sample_coverage_ratio"])
            for w in wins
            if w.get("sample_coverage_ratio") is not None
        ]
        span_ratios = [
            float(w["temporal_span_coverage_ratio"])
            for w in wins
            if w.get("temporal_span_coverage_ratio") is not None
        ]
        win_pres_ratio: float | None = round(pres_cnt / len(wins), 4)
        mean_cov_ratio: float | None = round(float(np.mean(cov_ratios)), 4) if cov_ratios else None
        mean_span_ratio: float | None = round(float(np.mean(span_ratios)), 4) if span_ratios else None
    else:
        win_pres_ratio = None
        mean_cov_ratio = None
        mean_span_ratio = None
        fb_cnt = 0

    return TelemetryCompletenessAudit(
        expected_sample_count=round(expected_n, 2),
        actual_sample_count=actual_n,
        effective_sampling_hz=round(eff_hz, 3),
        max_gap_ms=round(float(max_gap), 3) if max_gap is not None else None,
        num_windows_evaluated=len(wins),
        window_presence_ratio=win_pres_ratio,
        mean_sample_coverage_ratio=mean_cov_ratio,
        mean_temporal_span_coverage_ratio=mean_span_ratio,
        nearest_fallback_usage_count=fb_cnt,
        unavailable_hardware_fields=unavailable,
    )
