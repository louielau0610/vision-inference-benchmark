"""GPU-free unit tests for Stage B telemetry collector, unsupported fields, lifecycle, and overhead."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import torch

from vision_bench.telemetry import (
    TELEMETRY_RESOLUTION_DISCLAIMER,
    TELEMETRY_WINDOW_BOUNDARY,
    MockTelemetryBackend,
    TelemetryCollector,
    TelemetrySample,
    audit_telemetry_completeness,
    audit_trial_telemetry_alignment,
    decode_clock_event_reasons,
    measure_telemetry_overhead,
    slice_telemetry_window,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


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


class _InFlightWindowBoundaryBackend(MockTelemetryBackend):
    """Deterministic backend where a poll captures monotonic_ts inside [t0, t1] but appends AFTER online slice."""

    def __init__(self) -> None:
        super().__init__()
        self.trial_started = threading.Event()
        self.inflight_ts_captured = threading.Event()
        self.allow_inflight_return = threading.Event()
        self.inflight_ts: float | None = None
        self._calls = 0

    def poll(self) -> TelemetrySample:
        self._calls += 1
        if self._calls == 2:
            # First background poll: wait until trial window has opened, record timestamp inside window,
            # then pause (simulating ~1-3 ms NVML C call) until after main thread runs online slice_window().
            self.trial_started.wait(timeout=5.0)
            sample = super().poll()
            self.inflight_ts = sample.monotonic_ts
            self.inflight_ts_captured.set()
            self.allow_inflight_return.wait(timeout=5.0)
            return sample
        return super().poll()


def test_finalize_trial_windows_resolves_inflight_background_poll_race() -> None:
    """Deterministic regression test for samples timestamped in [t0, t1] but appended after online slicing."""
    backend = _InFlightWindowBoundaryBackend()
    collector = TelemetryCollector(backend=backend, interval_ms=5.0)
    collector.start()
    try:
        t0 = time.perf_counter()
        backend.trial_started.set()
        assert backend.inflight_ts_captured.wait(timeout=5.0), "Background poll did not capture in-flight ts"
        time.sleep(0.002)
        t1 = time.perf_counter()
        assert backend.inflight_ts is not None
        assert t0 <= backend.inflight_ts <= t1

        # Online slice runs BEFORE poll #2 appends its sample -> misses the in-flight sample!
        stale_online_win = collector.slice_window(t0, t1, allow_nearest_fallback=False)
        assert stale_online_win.num_samples == 0
        assert stale_online_win.window_boundary == TELEMETRY_WINDOW_BOUNDARY

        trials: list[dict[str, Any]] = [
            {
                "session_id": "race_s0",
                "condition": "R1",
                "trial_index": 2,
                "start_mono": t0,
                "end_mono": t1,
                "telemetry": stale_online_win.to_dict(),
            }
        ]

        # Must refuse finalization while collector is still running
        with pytest.raises(RuntimeError, match="must be stopped"):
            collector.finalize_trial_windows(trials)

        backend.allow_inflight_return.set()
    finally:
        backend.trial_started.set()
        backend.allow_inflight_return.set()
        collector.stop()

    # Before finalization, read-only audit detects the stale online window mismatch (0 vs >=1)
    pre_audit = audit_trial_telemetry_alignment(
        trials, collector.samples, interval_ms=5.0, allow_nearest_fallback=False
    )
    assert pre_audit["all_aligned"] is False
    assert pre_audit["num_mismatches"] == 1
    assert pre_audit["mismatches"][0]["stored_num_samples"] == 0
    assert pre_audit["mismatches"][0]["realigned_num_samples"] >= 1

    # Post-stop finalization recomputes from the immutable sample list and resolves the race cleanly
    collector.finalize_trial_windows(trials, allow_nearest_fallback=False)
    assert trials[0]["telemetry"]["num_samples"] >= 1
    assert trials[0]["telemetry"]["window_boundary"] == TELEMETRY_WINDOW_BOUNDARY

    post_audit = audit_trial_telemetry_alignment(
        trials, collector.samples, interval_ms=5.0, allow_nearest_fallback=False
    )
    assert post_audit["all_aligned"] is True
    assert post_audit["num_mismatches"] == 0


def test_slice_telemetry_window_uses_closed_interval_boundaries() -> None:
    """Confirm canonical closed-interval rule includes exact start_mono and end_mono endpoints."""
    samples = [
        {"monotonic_ts": 9.999, "sm_clock_mhz": 1800.0},
        {"monotonic_ts": 10.000, "sm_clock_mhz": 2000.0},
        {"monotonic_ts": 10.500, "sm_clock_mhz": 2100.0},
        {"monotonic_ts": 11.000, "sm_clock_mhz": 2200.0},
        {"monotonic_ts": 11.001, "sm_clock_mhz": 1900.0},
    ]
    win = slice_telemetry_window(samples, 10.000, 11.000, interval_ms=100.0, allow_nearest_fallback=False)
    assert win.window_boundary == TELEMETRY_WINDOW_BOUNDARY
    assert win.num_samples == 3
    assert win.sm_clock_mhz_mean == pytest.approx(2100.0)


def test_readonly_alignment_audit_reproduces_historical_g6_erratum_without_mutation() -> None:
    """Read-only verification of preserved historical G6 (1/60) and Exp G primary+control (0/360) alignment."""
    g6_json = REPO_ROOT / "results" / "baseline_stability_g6" / "exp_g6_isolated_residency.json"
    g6_tel = REPO_ROOT / "results" / "baseline_stability_g6" / "exp_g6_telemetry_samples.json"
    if g6_json.exists() and g6_tel.exists():
        g6 = json.loads(g6_json.read_text(encoding="utf-8"))
        tel = json.loads(g6_tel.read_text(encoding="utf-8"))
        by_sid = {e["session_id"]: e["samples"] for e in tel["isolated_residency"]}
        all_mismatches = []
        total_checked = 0
        for run in g6["process_runs"]:
            rep = audit_trial_telemetry_alignment(run["trials"], by_sid[run["session_id"]], interval_ms=100.0)
            total_checked += rep["num_trials_checked"]
            all_mismatches.extend(rep["mismatches"])
        assert total_checked == 60
        assert len(all_mismatches) == 1
        m = all_mismatches[0]
        assert m["session_id"] == "g6_block_0_R1_fp32_plus_fp16_model_copy"
        assert m["trial_index"] == 2
        assert m["stored_num_samples"] == 16
        assert m["realigned_num_samples"] == 17
        assert m["last_in_window_sample_before_end_ms"] is not None
        assert 0.0 <= m["last_in_window_sample_before_end_ms"] < 1.0

    g_json = REPO_ROOT / "results" / "baseline_stability" / "exp_g_baseline_stability.json"
    g_tel = REPO_ROOT / "results" / "baseline_stability" / "exp_g_telemetry_samples.json"
    if g_json.exists() and g_tel.exists():
        exp_g = json.loads(g_json.read_text(encoding="utf-8"))
        tel_g = json.loads(g_tel.read_text(encoding="utf-8"))
        total_g_checked = 0
        for sess, t_ent in zip(exp_g["primary_sessions"], tel_g["primary_sessions"], strict=True):
            rep = audit_trial_telemetry_alignment(sess["trials"], t_ent["samples"], interval_ms=100.0)
            total_g_checked += rep["num_trials_checked"]
            assert rep["all_aligned"] is True, rep["mismatches"]
        for model_key, sess_list in exp_g["control_sessions"].items():
            for sess, t_ent in zip(sess_list, tel_g["control_sessions"][model_key], strict=True):
                rep = audit_trial_telemetry_alignment(sess["trials"], t_ent["samples"], interval_ms=100.0)
                total_g_checked += rep["num_trials_checked"]
                assert rep["all_aligned"] is True, rep["mismatches"]
        assert total_g_checked == 360
