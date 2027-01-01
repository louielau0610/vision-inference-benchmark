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


class _BlockingStopTimeoutBackend(MockTelemetryBackend):
    """Controllable blocking backend that stalls poll #2 past stop(timeout_s=...) and detects any race."""

    def __init__(self) -> None:
        super().__init__()
        self.poll_entered = threading.Event()
        self.release_poll = threading.Event()
        self.closed_event = threading.Event()
        self._state_lock = threading.Lock()
        self._active_polls = 0
        self._poll_calls = 0
        self.concurrent_poll_detected = False
        self.concurrent_close_detected = False

    def open(self, interval_ms: float = 100.0) -> None:
        self.closed_event.clear()
        super().open(interval_ms=interval_ms)

    def poll(self) -> TelemetrySample:
        with self._state_lock:
            self._poll_calls += 1
            call_num = self._poll_calls
            if self._active_polls > 0:
                self.concurrent_poll_detected = True
            self._active_polls += 1
        try:
            if call_num == 2:
                # First background thread poll stalls until test explicitly releases it AFTER stop() times out
                self.poll_entered.set()
                self.release_poll.wait(timeout=5.0)
            sample = super().poll()
            # Tag sm_clock with open_count so cross-session contamination is immediately observable
            sample.sm_clock_mhz = float(2000 + self.open_count * 100)
            return sample
        finally:
            with self._state_lock:
                self._active_polls -= 1

    def close(self) -> None:
        with self._state_lock:
            if self._active_polls > 0:
                self.concurrent_close_detected = True
        super().close()
        self.closed_event.set()


def test_collector_stop_timeout_prevents_concurrent_close_finalization_and_next_run_pollution() -> None:
    """Deterministic timeout test proving no concurrent close, no false finalization, no leak, and no next-run pollution."""
    backend = _BlockingStopTimeoutBackend()
    collector = TelemetryCollector(backend=backend, interval_ms=5.0, stop_timeout_s=0.05)

    t0 = time.perf_counter()
    collector.start()
    try:
        assert backend.poll_entered.wait(timeout=5.0), "Background thread did not enter blocking poll #2"
        t1 = time.perf_counter()
        trials = [{"start_mono": t0, "end_mono": t1, "telemetry": None}]

        # stop() MUST return promptly after ~50ms timeout rather than hanging indefinitely
        t_stop0 = time.perf_counter()
        summary = collector.stop()
        stop_elapsed = time.perf_counter() - t_stop0
        assert stop_elapsed < 1.0

        # 1. Explicitly reports timeout and incomplete data
        assert summary.stop_timed_out is True
        assert summary.stop_status == "stop_timeout_thread_alive"
        assert summary.data_complete is False
        assert any("TelemetryStopTimeout" in err for err in summary.errors_recorded)
        comp = audit_telemetry_completeness(summary, [])
        assert comp.stop_timed_out is True
        assert comp.data_complete is False
        assert comp.stop_status == "stop_timeout_thread_alive"
        assert "collector_stop" in comp.unavailable_hardware_fields

        # 2. NEVER polls concurrently and NEVER closes backend while background thread is still inside poll()
        assert backend.concurrent_poll_detected is False
        assert backend.concurrent_close_detected is False
        assert backend.close_count == 0

        # 3. Refuses to mark timed-out / mutable collection as finalized
        assert collector.can_finalize is False
        with pytest.raises(RuntimeError, match="timed out"):
            collector.finalize_trial_windows(trials)

        # 4. Refuses to restart while previous thread is still alive on shared backend
        with pytest.raises(RuntimeError, match="still alive"):
            collector.start()

        count_at_timeout = len(collector.samples)
        assert count_at_timeout == 1  # Only initial synchronous poll #1

        # 5. Now release blocked poll -> deferred teardown closes backend ONCE with zero concurrent race
        backend.release_poll.set()
        assert backend.closed_event.wait(timeout=5.0), "Deferred backend.close() did not execute when thread unwound"
        # Wait briefly for thread exit so next start() sees clean exited thread
        assert collector._dangling_session is not None and collector._dangling_session.thread is not None
        collector._dangling_session.thread.join(timeout=2.0)

        assert backend.close_count == 1
        assert backend.concurrent_close_detected is False
        assert backend.concurrent_poll_detected is False

        # Late sample from timed-out poll was discarded; frozen timed-out snapshot did NOT silently mutate
        assert len(collector.samples) == count_at_timeout

        # Idempotent second stop() does NOT double-close backend and does NOT erase stop_timed_out=True
        summary_again = collector.stop()
        assert backend.close_count == 1
        assert summary_again.stop_timed_out is True
        assert summary_again.data_complete is False

        # 6. Next session starts cleanly with isolated state and ZERO pollution from old thread
        collector.start()
        time.sleep(0.03)
        s2 = collector.stop()
        assert backend.open_count == 2
        assert backend.close_count == 2
        assert s2.stop_timed_out is False
        assert s2.stop_status == "stopped_clean"
        assert s2.data_complete is True
        assert collector.can_finalize is True
        assert s2.num_samples >= 2
        # Every sample in session 2 carries session 2 tag (2200 MHz), zero session 1 (2100 MHz) pollution!
        assert all(samp.sm_clock_mhz == 2200.0 for samp in collector.samples)
    finally:
        backend.release_poll.set()


def test_exp_g_finalize_telemetry_handles_stop_timeout_gracefully() -> None:
    """Verify _finalize_telemetry marks trials incomplete instead of finalizing when collector.stop() times out."""
    from vision_bench.benchmarks.exp_g_stability import _finalize_telemetry

    backend = _BlockingStopTimeoutBackend()
    collector = TelemetryCollector(backend=backend, interval_ms=5.0, stop_timeout_s=0.05)
    t0 = time.perf_counter()
    collector.start()
    try:
        assert backend.poll_entered.wait(timeout=5.0)
        t1 = time.perf_counter()
        trials: list[dict[str, Any]] = [
            {
                "start_mono": t0,
                "end_mono": t1,
                "telemetry": collector.slice_window(t0, t1).to_dict(),
            }
        ]
        summary, raw_samples = _finalize_telemetry(trials, collector)
        assert summary is not None
        assert summary["stop_timed_out"] is True
        assert summary["data_complete"] is False
        assert trials[0]["telemetry"]["coverage_ok"] is False
        assert trials[0]["telemetry"]["coverage_quality"] == "incomplete_stop_timeout"
        assert len(raw_samples) == 1
    finally:
        backend.release_poll.set()
        backend.closed_event.wait(timeout=5.0)
