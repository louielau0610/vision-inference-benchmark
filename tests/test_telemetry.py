"""GPU-free unit tests for Stage B telemetry collector, unsupported fields, lifecycle, and overhead."""

from __future__ import annotations

import time

import pytest
import torch

from vision_bench.telemetry import (
    TELEMETRY_RESOLUTION_DISCLAIMER,
    MockTelemetryBackend,
    TelemetryCollector,
    audit_telemetry_completeness,
    decode_clock_event_reasons,
    measure_telemetry_overhead,
)


def test_clock_event_reason_bitmask_decoding() -> None:
    assert decode_clock_event_reasons(None) is None
    assert decode_clock_event_reasons(0) == ["none"]
    assert decode_clock_event_reasons(0x4) == ["sw_power_cap"]
    assert decode_clock_event_reasons(0x4 | 0x20) == ["sw_power_cap", "sw_thermal_slowdown"]
    assert "unknown_0x8000" in (decode_clock_event_reasons(0x8000) or [])


def test_mock_telemetry_unsupported_fields_stay_null_and_never_crash() -> None:
    backend = MockTelemetryBackend(
        unsupported_fields={"power_limit_w", "temperature_c"},
        fail_on_poll_index=1,  # Inject transient poll exception
    )
    collector = TelemetryCollector(backend=backend, interval_ms=25.0)
    with collector:
        t_start = time.perf_counter()
        time.sleep(0.12)
        t_end = time.perf_counter()

    summary = collector.summarize_session()
    assert summary.backend_name == "mock"
    assert summary.num_samples >= 2
    assert summary.effective_hz > 0.0
    assert summary.resolution_disclaimer == TELEMETRY_RESOLUTION_DISCLAIMER
    # Injected poll failure was recorded non-fatally without crashing collection
    assert len(summary.errors_recorded) == 1
    assert "Injected mock telemetry poll error" in summary.errors_recorded[0]

    # Unsupported fields MUST be None (never fabricated as 0) with explicit unsupported status
    for sample in collector.samples:
        assert sample.power_limit_w is None
        assert sample.temperature_c is None
        assert sample.sm_clock_mhz == 2100.0
    assert summary.field_support["power_limit_w"]["supported"] is False
    assert summary.field_support["power_limit_w"]["status"] == "unsupported"
    assert summary.field_support["sm_clock_mhz"]["supported"] is True

    # Monotonic-clock window alignment & coverage depth diagnostics
    win = collector.slice_window(t_start, t_end)
    assert win.coverage_ok is True
    assert win.has_in_window_sample is True
    assert win.num_samples >= 1
    assert win.expected_samples >= 1.0
    assert 0.0 < win.sample_coverage_ratio <= 1.0
    assert win.coverage_quality in {"full", "partial"}
    assert win.sm_clock_mhz_mean == pytest.approx(2100.0)
    assert win.power_limit_w_mean is None
    assert win.temperature_c_mean is None
    assert "sw_power_cap" in win.clock_event_reasons_observed

    comp = audit_telemetry_completeness(summary, [win])
    assert comp.actual_sample_count == summary.num_samples
    assert comp.expected_sample_count >= 1.0
    assert comp.window_presence_ratio == 1.0
    assert "power_limit_w" in comp.unavailable_hardware_fields
    assert "temperature_c" in comp.unavailable_hardware_fields


def test_telemetry_repeated_start_stop_and_exception_cleanup() -> None:
    backend = MockTelemetryBackend()
    collector = TelemetryCollector(backend=backend, interval_ms=20.0)

    # Cycle 1: normal start/stop
    collector.start()
    assert collector.is_running is True
    time.sleep(0.06)
    s1 = collector.stop()
    assert collector.is_running is False
    assert s1.num_samples >= 2

    # Cycle 2: repeated start/stop in same process resets buffer cleanly
    collector.start()
    time.sleep(0.06)
    s2 = collector.stop()
    assert s2.num_samples >= 2
    assert backend.open_count == 2
    assert backend.close_count == 2

    # Cycle 3: exception inside context manager STILL releases backend cleanly
    with pytest.raises(ValueError, match="simulated crash"), collector:
        time.sleep(0.03)
        raise ValueError("simulated crash")

    assert collector.is_running is False
    assert backend.open_count == 3
    assert backend.close_count == 3


def test_measure_telemetry_overhead_randomized_paired_cpu() -> None:
    x = torch.randn(16, 32)
    w = torch.randn(32, 32)

    def _work() -> None:
        for _ in range(30):
            _ = x @ w

    rep = measure_telemetry_overhead(
        workload_fn=_work,
        backend_factory=lambda: MockTelemetryBackend(),
        device=torch.device("cpu"),
        interval_ms=25.0,
        num_pairs=5,
        warmup_iters=1,
        seed=42,
    )
    assert rep.backend_name == "mock"
    assert rep.num_pairs == 5
    assert len(rep.raw_disabled_ms) == 5
    assert len(rep.raw_enabled_ms) == 5
    assert len(rep.pair_order) == 5
    assert rep.disabled_mean_ms > 0.0
    assert rep.enabled_mean_ms > 0.0
    assert rep.relative_overhead_ci95_low_pct is not None
    assert rep.relative_overhead_ci95_high_pct is not None
    assert rep.estimator == "ratio_of_means_paired_bootstrap"
    expected_rel = ((rep.enabled_mean_ms / rep.disabled_mean_ms) - 1.0) * 100.0
    assert rep.relative_overhead_pct == pytest.approx(expected_rel, rel=1e-9)
    assert rep.relative_overhead_ci95_low_pct <= rep.relative_overhead_pct <= rep.relative_overhead_ci95_high_pct
    assert rep.total_telemetry_samples >= 5
