"""Typed schemas for read-only GPU/host telemetry samples, window summaries, and overhead audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

TELEMETRY_RESOLUTION_DISCLAIMER = (
    "Hardware telemetry sampled at ~10 Hz (default 100 ms interval) reflects macro device "
    "state over multi-batch trial windows and must not be interpreted as instantaneous "
    "per-CUDA-kernel state."
)

# Canonical trial-to-telemetry window alignment rule: closed interval [start_mono, end_mono].
TELEMETRY_WINDOW_BOUNDARY = "closed_interval_monotonic_ts"


@dataclass
class FieldSupportStatus:
    """Explicit support record for a single telemetry field (never fabricated as zero)."""

    field_name: str
    supported: bool
    status: str  # "supported", "unsupported", "unavailable"
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TelemetrySample:
    """Single read-only hardware and host telemetry observation."""

    monotonic_ts: float
    utc_ts: str
    device_index: int
    gpu_uuid: str | None = None
    device_name: str | None = None
    sm_clock_mhz: float | None = None
    graphics_clock_mhz: float | None = None
    memory_clock_mhz: float | None = None
    gpu_utilization_pct: float | None = None
    memory_utilization_pct: float | None = None
    temperature_c: float | None = None
    power_draw_w: float | None = None
    power_limit_w: float | None = None
    enforced_power_limit_w: float | None = None
    pstate: str | None = None
    clock_event_reasons_bitmask: int | None = None
    clock_event_reasons: list[str] | None = None
    vram_used_mb: float | None = None
    vram_free_mb: float | None = None
    vram_total_mb: float | None = None
    torch_allocated_mb: float | None = None
    torch_reserved_mb: float | None = None
    torch_peak_allocated_mb: float | None = None
    host_cpu_utilization_pct: float | None = None
    host_ram_available_gb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TelemetryWindowSummary:
    """Aggregated telemetry statistics aligned to a trial's [start, end] monotonic interval."""

    start_mono: float
    end_mono: float
    duration_ms: float
    num_samples: int
    used_nearest_fallback: bool
    coverage_ok: bool
    has_in_window_sample: bool = False
    expected_samples: float = 0.0
    sample_coverage_ratio: float = 0.0
    temporal_span_coverage_ratio: float = 0.0
    max_internal_gap_ms: float | None = None
    coverage_quality: str = "missing"  # "full", "partial", "nearest_fallback_only", "missing"
    sm_clock_mhz_mean: float | None = None
    sm_clock_mhz_min: float | None = None
    sm_clock_mhz_max: float | None = None
    graphics_clock_mhz_mean: float | None = None
    memory_clock_mhz_mean: float | None = None
    gpu_utilization_pct_mean: float | None = None
    memory_utilization_pct_mean: float | None = None
    temperature_c_mean: float | None = None
    temperature_c_max: float | None = None
    power_draw_w_mean: float | None = None
    power_draw_w_max: float | None = None
    power_limit_w_mean: float | None = None
    enforced_power_limit_w_mean: float | None = None
    vram_used_mb_max: float | None = None
    vram_free_mb_min: float | None = None
    torch_allocated_mb_max: float | None = None
    torch_reserved_mb_max: float | None = None
    torch_peak_allocated_mb_max: float | None = None
    host_cpu_utilization_pct_mean: float | None = None
    host_ram_available_gb_min: float | None = None
    pstates_observed: list[str] = field(default_factory=list)
    clock_event_reasons_observed: list[str] = field(default_factory=list)
    window_boundary: str = TELEMETRY_WINDOW_BOUNDARY

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TelemetryCompletenessAudit:
    """Session-level telemetry completeness diagnostics distinguishing presence vs. coverage depth."""

    expected_sample_count: float
    actual_sample_count: int
    effective_sampling_hz: float
    max_gap_ms: float | None
    num_windows_evaluated: int
    window_presence_ratio: float | None
    mean_sample_coverage_ratio: float | None
    mean_temporal_span_coverage_ratio: float | None
    nearest_fallback_usage_count: int
    unavailable_hardware_fields: dict[str, str]
    stop_status: str = "stopped_clean"
    stop_timed_out: bool = False
    data_complete: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TelemetrySessionSummary:
    """Metadata and quality metrics for a completed telemetry capture session."""

    backend_name: str
    device_index: int
    gpu_uuid: str | None
    device_name: str | None
    requested_interval_ms: float
    start_mono: float
    end_mono: float
    duration_s: float
    num_samples: int
    effective_hz: float
    mean_interval_ms: float | None
    p95_interval_ms: float | None
    max_gap_ms: float | None
    gap_count_gt_2x: int
    errors_recorded: list[str]
    field_support: dict[str, dict[str, Any]]
    resolution_disclaimer: str = TELEMETRY_RESOLUTION_DISCLAIMER
    stop_status: str = "stopped_clean"
    stop_timed_out: bool = False
    data_complete: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TelemetryOverheadReport:
    """Randomized paired evaluation of telemetry collection overhead on inference latency."""

    backend_name: str
    interval_ms: float
    num_pairs: int
    seed: int
    disabled_mean_ms: float
    disabled_std_ms: float
    enabled_mean_ms: float
    enabled_std_ms: float
    paired_diff_ms_mean: float
    paired_diff_ms_ci95_low: float | None
    paired_diff_ms_ci95_high: float | None
    relative_overhead_pct: float
    relative_overhead_ci95_low_pct: float | None
    relative_overhead_ci95_high_pct: float | None
    effective_sampling_hz: float
    total_telemetry_samples: int
    pair_order: list[list[str]]
    raw_disabled_ms: list[float]
    raw_enabled_ms: list[float]
    estimator: str = "ratio_of_means_paired_bootstrap"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
