"""Pure CPU/statistical tests for Stage F analysis and Stage G performance regression detection."""

from __future__ import annotations

import numpy as np
import pytest

from vision_bench.metrics.stability import (
    RegressionThresholds,
    analyze_execution_order_effect,
    block_bootstrap_paired_diff,
    evaluate_performance_stability,
    fit_exploratory_latency_regression,
    flag_outliers_and_sensitivity,
    summarize_stability_series,
)


def test_stage_f_outlier_flagging_retains_raw_data_and_reports_sensitivity() -> None:
    vals = [100.0, 100.5, 99.8, 100.2, 100.1, 99.9, 100.3, 180.0]  # Last value is a huge spike
    out = flag_outliers_and_sensitivity(vals, mad_z_threshold=3.5, seed=42)
    assert out["num_flagged"] == 1
    assert out["flagged_indices"] == [7]
    assert out["full_sample"]["n_samples"] == 8
    assert out["sensitivity_excluding_flagged"]["n_samples"] == 7
    assert out["full_sample"]["mean"] > 108.0
    assert out["sensitivity_excluding_flagged"]["mean"] == pytest.approx(100.114, abs=0.05)


def test_stage_f_block_bootstrap_order_effect_and_exploratory_regression() -> None:
    sess_pairs = {
        "s0": ([100.0, 101.0, 99.5, 100.5, 100.0], [115.0, 116.2, 114.8, 115.5, 115.0]),
        "s1": ([102.0, 101.5, 102.5, 101.8, 102.2], [117.1, 116.6, 117.8, 116.9, 117.4]),
        "s2": ([98.5, 99.0, 98.8, 99.2, 98.9], [113.5, 114.1, 113.9, 114.2, 114.0]),
    }
    res = block_bootstrap_paired_diff(sess_pairs, seed=42)
    assert res["n_sessions"] == 3
    assert res["total_pairs"] == 15
    assert res["pooled_diff_mean"] == pytest.approx(15.14, abs=0.2)
    assert res["statistically_significant_95"] is True
    assert res["between_session_ref_std"] > 1.0
    assert res["session_uncertainty_note"] is not None

    # Synthetic trial table with upward order drift + clock drop
    rng = np.random.default_rng(7)
    rows = []
    for s_idx in range(2):
        for pos in range(12):
            cond = "G0" if pos % 2 == 0 else "G1"
            clk = 2100.0 - 20.0 * pos
            lat = 100.0 + (5.0 if cond == "G1" else 0.0) + 0.8 * pos + float(rng.normal(0, 0.2))
            rows.append(
                {
                    "condition": cond,
                    "session_id": f"s{s_idx}",
                    "latency_ms": lat,
                    "execution_position": pos,
                    "elapsed_s": pos * 1.5,
                    "sm_clock_mhz": clk,
                    "temperature_c": 55.0 + 0.5 * pos,
                    "power_draw_w": 80.0 - 0.3 * pos,
                }
            )
    oe = analyze_execution_order_effect(rows)
    assert oe["position_spearman_rho"] is not None and oe["position_spearman_rho"] > 0.5

    reg = fit_exploratory_latency_regression(rows, reference_condition="G0")
    assert reg["status"] == "ok"
    assert reg["analysis_type"] == "exploratory_descriptive_association"
    assert "must not be interpreted as causal" in reg["causal_caveat"]
    assert reg["r_squared"] > 0.85


def _base_valid_inputs() -> dict:
    s0 = summarize_stability_series([100.0, 100.2, 99.9, 100.1, 100.0, 99.8, 100.3, 100.1, 99.9, 100.2]).to_dict()
    s1 = summarize_stability_series([100.5, 100.7, 100.4, 100.6, 100.5, 100.3, 100.8, 100.6, 100.4, 100.7]).to_dict()
    # Statistically significant (+0.5%) yet practically negligible (<5% warn threshold!)
    pcomp = block_bootstrap_paired_diff(
        {
            "s0": ([100.0] * 5, [100.5] * 5),
            "s1": ([100.2] * 5, [100.7] * 5),
        }
    )
    cfg = {
        "model": "vit_b_16",
        "weights_version": "V1",
        "batch_size": 32,
        "num_samples": 250,
        "last_batch_size": 26,
        "timing_subset_fingerprint": "abc123",
        "tf32_matmul_allowed": False,
        "tf32_cudnn_allowed": False,
    }
    return {
        "condition_summaries": {"G0": s0, "G1": s1},
        "reference_condition": "G0",
        "paired_comparisons": {"G1": pcomp},
        "condition_configs": {"G0": dict(cfg), "G1": dict(cfg)},
        "parity_checks": {"G0": {"max_abs_logit_diff": 0.0, "top1_agreement": 1.0}, "G1": {"max_abs_logit_diff": 1e-6, "top1_agreement": 1.0}},
        "telemetry_coverage_ratio": 1.0,
        "clock_observations_mhz": [2100.0, 2085.0, 2115.0, 2090.0],
        "thresholds": RegressionThresholds(),
        "is_gpu_hardware_run": False,
    }


def test_stage_g_passes_clean_run_and_separates_statistical_from_practical_significance() -> None:
    inp = _base_valid_inputs()
    rep = evaluate_performance_stability(**inp)
    assert rep["overall_status"] == "PASS"
    assert rep["is_gpu_hardware_verification"] is False
    assert "does NOT constitute real GPU performance verification" in rep["environment_scope_note"]
    by_name = {c["check_name"]: c for c in rep["checks"]}
    assert by_name["fp32_baseline_drift"]["status"] == "PASS"
    assert by_name["fp32_baseline_drift"]["statistically_significant"] is True
    assert by_name["fp32_baseline_drift"]["practically_significant"] is False


def test_stage_g_detects_all_failure_warn_and_inconclusive_modes() -> None:
    # 1. Practical FP32 drift (>10%), high CV (>15%), parity failure, config mismatch, clock drop, coverage gap
    inp = _base_valid_inputs()
    inp["condition_summaries"]["G1"]["cv_pct"] = 18.5
    inp["paired_comparisons"]["G1"]["pooled_relative_diff_pct"] = 43.2
    inp["paired_comparisons"]["G1"]["per_session"]["s1"]["cand_mean"] = 135.0
    inp["condition_configs"]["G1"]["tf32_matmul_allowed"] = True
    inp["parity_checks"]["G1"] = {"max_abs_logit_diff": 0.05, "top1_agreement": 0.96}
    inp["telemetry_coverage_ratio"] = 0.50
    inp["clock_observations_mhz"] = [2100.0, 2100.0, 1400.0]

    rep = evaluate_performance_stability(**inp)
    assert rep["overall_status"] == "FAIL"
    by_name = {c["check_name"]: c for c in rep["checks"]}
    assert by_name["fp32_baseline_drift"]["status"] == "FAIL"
    assert by_name["trial_variance"]["status"] == "FAIL"
    assert by_name["cross_session_stability"]["status"] == "FAIL"
    assert by_name["execution_configuration_consistency"]["status"] == "FAIL"
    assert by_name["numerical_parity"]["status"] == "FAIL"
    assert by_name["telemetry_coverage"]["status"] == "FAIL"
    assert by_name["clock_stability"]["status"] == "FAIL"

    # 2. INCONCLUSIVE states when samples < 3, single session, telemetry disabled, no clock samples
    inc = _base_valid_inputs()
    inc["condition_summaries"]["G0"]["n_samples"] = 2
    inc["paired_comparisons"]["G1"]["n_sessions"] = 1
    inc["telemetry_coverage_ratio"] = None
    inc["clock_observations_mhz"] = None
    rep_inc = evaluate_performance_stability(**inc)
    by_inc = {c["check_name"]: c for c in rep_inc["checks"]}
    assert by_inc["sample_size_sufficiency"]["status"] == "INCONCLUSIVE"
    assert by_inc["cross_session_stability"]["status"] == "INCONCLUSIVE"
    assert by_inc["telemetry_coverage"]["status"] == "INCONCLUSIVE"
    assert by_inc["clock_stability"]["status"] == "INCONCLUSIVE"
