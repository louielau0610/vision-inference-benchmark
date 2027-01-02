"""Pure CPU/statistical tests for Stage F analysis and Stage G performance regression detection."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from vision_bench.benchmarks.exp_g_stability import (
    _aggregate_adaptive_reevaluation,
    _aggregate_multisession_core,
)
from vision_bench.metrics.stability import (
    RegressionThresholds,
    analyze_execution_order_effect,
    audit_historical_adaptive_reevaluation,
    block_bootstrap_paired_diff,
    block_bootstrap_paired_ratio_ci,
    evaluate_performance_stability,
    fit_exploratory_latency_regression,
    flag_outliers_and_sensitivity,
    paired_ratio_of_means_ci,
    summarize_stability_series,
    validate_adaptive_reeval_sessions,
)
from vision_bench.visualization.plots import _write_markdown_report
from vision_bench.visualization.stability_plots import plot_adaptive_controlled_reeval

REPO_ROOT = Path(__file__).resolve().parents[1]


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


def _make_clean_multisession_fixture() -> list[dict]:
    """Build a 3-session, 2-condition clean Experiment G session list for fault-injection testing."""
    sessions = []
    for s_idx in range(3):
        sid = f"session_{s_idx}"
        cfg_base = {
            "model": "vit_b_16",
            "weights_version": "ViT_B_16_Weights.IMAGENET1K_V1",
            "batch_size": 32,
            "num_samples": 250,
            "last_batch_size": 26,
            "timing_subset_fingerprint": "b5c2a9a9694fba17",
            "tf32_matmul_allowed": False,
            "tf32_cudnn_allowed": False,
            "invariants": {
                "is_eval": True,
                "all_params_fp32": True,
                "all_float_buffers_fp32": True,
            },
        }
        trials = []
        pos = 0
        for t_idx in range(5):
            for cond, base_ms in (("G0_standalone_fp32", 1590.0), ("G1_amp_bf16_context", 1594.0)):
                trials.append(
                    {
                        "session_id": sid,
                        "condition": cond,
                        "trial_index": t_idx,
                        "execution_position": pos,
                        "elapsed_s": pos * 1.6,
                        "latency_ms": base_ms + (s_idx * 2.0) + (t_idx * 0.5),
                        "telemetry": {
                            "coverage_ok": True,
                            "sm_clock_mhz_mean": 1900.0,
                            "temperature_c_mean": 75.0,
                            "power_draw_w_mean": 72.0,
                        },
                    }
                )
                pos += 1
        sessions.append(
            {
                "session_id": sid,
                "active_conditions": ["G0_standalone_fp32", "G1_amp_bf16_context"],
                "condition_configs": {
                    "G0_standalone_fp32": copy.deepcopy(cfg_base),
                    "G1_amp_bf16_context": copy.deepcopy(cfg_base),
                },
                "parity_checks": {
                    "G0_standalone_fp32": {
                        "max_abs_logit_diff": 0.0,
                        "mean_abs_logit_diff": 0.0,
                        "top1_agreement": 1.0,
                        "exact_bitwise_equal": True,
                    },
                    "G1_amp_bf16_context": {
                        "max_abs_logit_diff": 0.0,
                        "mean_abs_logit_diff": 0.0,
                        "top1_agreement": 1.0,
                        "exact_bitwise_equal": True,
                    },
                },
                "trials": trials,
            }
        )
    return sessions


def test_cross_session_fault_injection_detects_all_config_pairing_and_parity_bugs() -> None:
    thr = RegressionThresholds(min_trials_per_condition=5)

    # 0. Clean 3-session baseline MUST PASS
    clean = _make_clean_multisession_fixture()
    res_clean = _aggregate_multisession_core(clean, thresholds=thr, seed=42, is_gpu_run=True)
    assert res_clean["regression_audit"]["overall_status"] == "PASS"
    assert res_clean["regression_audit"]["comparability_valid"] is True
    assert res_clean["parity_checks"]["G1_amp_bf16_context"]["exact_bitwise_equal"] is True

    # 1. Fault: session_1 changes TF32 on G1_amp_bf16_context
    s_tf32 = _make_clean_multisession_fixture()
    s_tf32[1]["condition_configs"]["G1_amp_bf16_context"]["tf32_matmul_allowed"] = True
    r_tf32 = _aggregate_multisession_core(s_tf32, thresholds=thr, seed=42, is_gpu_run=True)["regression_audit"]
    assert r_tf32["overall_status"] == "FAIL"
    assert r_tf32["comparability_valid"] is False
    assert any(
        d["session_id"] == "session_1" and d["condition"] == "G1_amp_bf16_context" and d["field"] == "tf32_matmul_allowed"
        for d in r_tf32["configuration_discrepancies"]
    )

    # 2. Fault: session_2 changes timing_subset_fingerprint on G0_standalone_fp32
    s_fp = _make_clean_multisession_fixture()
    s_fp[2]["condition_configs"]["G0_standalone_fp32"]["timing_subset_fingerprint"] = "WRONG"
    r_fp = _aggregate_multisession_core(s_fp, thresholds=thr, seed=42, is_gpu_run=True)["regression_audit"]
    assert r_fp["overall_status"] == "FAIL"
    assert any(
        d["session_id"] == "session_2" and d["field"] == "timing_subset_fingerprint"
        for d in r_fp["configuration_discrepancies"]
    )

    # 3. Fault: weights_version altered in session_1
    s_wt = _make_clean_multisession_fixture()
    s_wt[1]["condition_configs"]["G0_standalone_fp32"]["weights_version"] = "OTHER_WEIGHTS"
    r_wt = _aggregate_multisession_core(s_wt, thresholds=thr, seed=42, is_gpu_run=True)["regression_audit"]
    assert r_wt["overall_status"] == "FAIL"
    assert any(d["field"] == "weights_version" for d in r_wt["configuration_discrepancies"])

    # 4. Fault: missing required field across BOTH conditions (two None values must NOT pass as equal!)
    s_miss = _make_clean_multisession_fixture()
    for sess in s_miss:
        for cdict in sess["condition_configs"].values():
            cdict["timing_subset_fingerprint"] = None
    r_miss = _aggregate_multisession_core(s_miss, thresholds=thr, seed=42, is_gpu_run=True)["regression_audit"]
    assert r_miss["overall_status"] == "FAIL"
    assert any(d["reason"] == "missing_required_field" for d in r_miss["configuration_discrepancies"])

    # 5. Fault: session_2 missing control condition G1_amp_bf16_context
    s_cov = _make_clean_multisession_fixture()
    del s_cov[2]["condition_configs"]["G1_amp_bf16_context"]
    s_cov[2]["active_conditions"] = ["G0_standalone_fp32"]
    s_cov[2]["trials"] = [t for t in s_cov[2]["trials"] if t["condition"] != "G1_amp_bf16_context"]
    r_cov = _aggregate_multisession_core(s_cov, thresholds=thr, seed=42, is_gpu_run=True)["regression_audit"]
    assert r_cov["overall_status"] == "FAIL"
    assert any(d["reason"] == "missing_condition_in_session" for d in r_cov["configuration_discrepancies"])

    # 6. Fault: duplicate trial_index in session_1
    s_dup = _make_clean_multisession_fixture()
    dup_trial = copy.deepcopy(s_dup[1]["trials"][0])
    s_dup[1]["trials"].append(dup_trial)
    r_dup = _aggregate_multisession_core(s_dup, thresholds=thr, seed=42, is_gpu_run=True)["regression_audit"]
    assert r_dup["overall_status"] == "FAIL"
    assert any(d["reason"] == "duplicate_trial_index" for d in r_dup["configuration_discrepancies"])

    # 7. Fault: incomplete trial pairing (drop last trial of G1 in session_0)
    s_pair = _make_clean_multisession_fixture()
    s_pair[0]["trials"] = [
        t for t in s_pair[0]["trials"] if not (t["condition"] == "G1_amp_bf16_context" and t["trial_index"] == 4)
    ]
    r_pair = _aggregate_multisession_core(s_pair, thresholds=thr, seed=42, is_gpu_run=True)["regression_audit"]
    assert r_pair["overall_status"] == "FAIL"
    assert any(d["reason"] == "incomplete_trial_pairing" for d in r_pair["configuration_discrepancies"])

    # 8. Fault: subsequent session numerical parity violation + logical AND on exact_bitwise_equal
    s_par = _make_clean_multisession_fixture()
    s_par[2]["parity_checks"]["G1_amp_bf16_context"] = {
        "max_abs_logit_diff": 0.05,
        "mean_abs_logit_diff": 0.004,
        "top1_agreement": 0.98,
        "exact_bitwise_equal": False,
    }
    agg_par = _aggregate_multisession_core(s_par, thresholds=thr, seed=42, is_gpu_run=True)
    assert agg_par["parity_checks"]["G1_amp_bf16_context"]["max_abs_logit_diff"] == pytest.approx(0.05)
    assert agg_par["parity_checks"]["G1_amp_bf16_context"]["top1_agreement"] == pytest.approx(0.98)
    assert agg_par["parity_checks"]["G1_amp_bf16_context"]["exact_bitwise_equal"] is False
    assert agg_par["regression_audit"]["overall_status"] == "FAIL"
    by_chk = {c["check_name"]: c for c in agg_par["regression_audit"]["checks"]}
    assert by_chk["numerical_parity"]["status"] == "FAIL"
    assert "session_2.G1_amp_bf16_context" in by_chk["numerical_parity"]["evidence"]


def test_real_published_exp_g_passes_strict_repaired_multisession_audit() -> None:
    """Confirm the already-published Experiment G primary artifact passes the repaired cross-session audit."""
    exp_g_path = REPO_ROOT / "results" / "baseline_stability" / "exp_g_baseline_stability.json"
    if not exp_g_path.exists():
        pytest.skip("Published baseline_stability artifact not present")
    payload = json.loads(exp_g_path.read_text(encoding="utf-8"))
    re_audit = _aggregate_multisession_core(
        payload["primary_sessions"],
        reference_condition="G0_standalone_fp32",
        thresholds=RegressionThresholds(),
        seed=42,
        is_gpu_run=True,
    )
    assert re_audit["regression_audit"]["overall_status"] == "PASS"
    assert re_audit["regression_audit"]["comparability_valid"] is True
    assert re_audit["regression_audit"]["configuration_discrepancies"] == []
    for cond, pinfo in re_audit["parity_checks"].items():
        assert pinfo["max_abs_logit_diff"] == 0.0, cond
        assert pinfo["top1_agreement"] == 1.0, cond
        assert pinfo["exact_bitwise_equal"] is True, cond


def test_ratio_of_means_estimator_consistency_and_published_speedup_cis() -> None:
    """Verify point estimate and paired bootstrap CI evaluate the exact same ratio-of-means functional."""
    # Skewed paired data where mean(cand/ref - 1) differs sharply from mean(cand)/mean(ref) - 1!
    ref = [100.0, 100.0, 100.0, 100.0, 1000.0]
    cand = [150.0, 150.0, 150.0, 150.0, 1000.0]
    expected_pct = (np.mean(cand) / np.mean(ref) - 1.0) * 100.0  # +14.2857% (vs mean-of-ratios +40%!)
    res = paired_ratio_of_means_ci(ref, cand, as_percent_change=True, n_resamples=2000, seed=42)
    assert res["point_estimate"] == pytest.approx(expected_pct, rel=1e-9)
    assert res["ci95_low"] <= res["point_estimate"] <= res["ci95_high"]
    # For constant-offset subset, the old mean-of-ratios would center around +40%; ratio-of-means must stay bounded
    assert res["point_estimate"] < 20.0

    # Cross-check real published adaptive re-evaluation ratio-of-means speedup CIs
    exp_g_path = REPO_ROOT / "results" / "baseline_stability" / "exp_g_baseline_stability.json"
    if exp_g_path.exists():
        payload = json.loads(exp_g_path.read_text(encoding="utf-8"))
        for model_key, exp_sp, lo_band, hi_band in [
            ("vit_b_16", 2.464905, (2.42, 2.455), (2.475, 2.51)),
            ("resnet50", 2.127619, (2.085, 2.12), (2.135, 2.17)),
        ]:
            rd = payload["adaptive_reevaluation"][model_key]
            trials = rd["per_session_trials"]
            sess_pairs: dict[str, tuple[list[float], list[float]]] = {}
            for sid in sorted({t["session_id"] for t in trials}):
                rmap = {t["trial_index"]: float(t["latency_ms"]) for t in trials if t["session_id"] == sid and t["policy"] == "strict_fp32"}
                amap = {t["trial_index"]: float(t["latency_ms"]) for t in trials if t["session_id"] == sid and t["policy"].startswith("adaptive_")}
                common = sorted(set(rmap) & set(amap))
                sess_pairs[sid] = ([rmap[i] for i in common], [amap[i] for i in common])
            sp_ci = block_bootstrap_paired_ratio_ci(sess_pairs, invert_for_speedup=True, seed=42)
            assert sp_ci["point_estimate"] == pytest.approx(exp_sp, abs=1e-4)
            assert lo_band[0] <= sp_ci["ci95_low"] <= lo_band[1]
            assert hi_band[0] <= sp_ci["ci95_high"] <= hi_band[1]


def _make_clean_adaptive_sessions(
    *,
    model: str = "vit_b_16",
    batch_size: int = 32,
    low_precision: str = "bf16_amp",
    margin_threshold: float = 0.02,
    num_sessions: int = 3,
    num_trials: int = 4,
) -> list[dict]:
    """Build a clean multi-session adaptive_reevaluation fixture for fault-injection testing."""
    static_key = f"static_{low_precision}"
    adapt_key = f"adaptive_{low_precision}_margin_{margin_threshold:g}"
    rel_base = {
        "strict_fp32": {
            "num_samples_timing_subset": 250,
            "residual_top1_flips_vs_fp32": 0,
            "residual_disagreement_rate_vs_fp32": 0.0,
            "ground_truth_top1_acc_timing_subset": 0.904,
            "fallback_rate": 0.0,
            "fallback_samples": 0,
            "total_samples": 250,
            "zero_fallback_batches": 8,
            "partial_fallback_batches": 0,
            "full_fallback_batches": 0,
        },
        static_key: {
            "num_samples_timing_subset": 250,
            "residual_top1_flips_vs_fp32": 0,
            "residual_disagreement_rate_vs_fp32": 0.0,
            "ground_truth_top1_acc_timing_subset": 0.904,
            "fallback_rate": 0.0,
            "fallback_samples": 0,
            "total_samples": 250,
            "zero_fallback_batches": 8,
            "partial_fallback_batches": 0,
            "full_fallback_batches": 0,
        },
        adapt_key: {
            "num_samples_timing_subset": 250,
            "residual_top1_flips_vs_fp32": 0,
            "residual_disagreement_rate_vs_fp32": 0.0,
            "ground_truth_top1_acc_timing_subset": 0.904,
            "fallback_rate": 0.008,
            "fallback_samples": 2,
            "total_samples": 250,
            "zero_fallback_batches": 6,
            "partial_fallback_batches": 2,
            "full_fallback_batches": 0,
        },
    }
    sessions = []
    for s_idx in range(num_sessions):
        sid = f"reeval_{model}_s{s_idx}"
        trials = []
        pos = 0
        for t_idx in range(num_trials):
            for pol, lat in (
                ("strict_fp32", 1610.0 + s_idx * 3.0 + t_idx * 0.5),
                (static_key, 638.0 + s_idx * 1.5 + t_idx * 0.3),
                (adapt_key, 654.0 + s_idx * 1.5 + t_idx * 0.3),
            ):
                trials.append(
                    {
                        "session_id": sid,
                        "model": model,
                        "batch_size": batch_size,
                        "policy": pol,
                        "trial_index": t_idx,
                        "execution_position": pos,
                        "latency_ms": lat,
                    }
                )
                pos += 1
        sessions.append(
            {
                "session_id": sid,
                "pid": 10000 + s_idx,
                "model": model,
                "batch_size": batch_size,
                "low_precision": low_precision,
                "margin_threshold": margin_threshold,
                "expected_trials_per_session": num_trials,
                "tf32_state": {"tf32_matmul_allowed": False, "tf32_cudnn_allowed": False},
                "timing_subset_fingerprint": "b5c2a9a9694fba17",
                "reliability_250": copy.deepcopy(rel_base),
                "trials": trials,
            }
        )
    return sessions


def _assert_pooled_estimates_suppressed(agg: dict) -> None:
    assert agg["comparability_valid"] is False
    assert agg["comparability_status"] == "FAIL"
    assert agg["pooled_estimates_status"] == "suppressed_non_comparable"
    assert agg["comparability_discrepancies"]
    for key in (
        "policy_summaries",
        "static_speedup_vs_matched_fp32",
        "static_speedup_ci95",
        "adaptive_speedup_vs_matched_fp32",
        "adaptive_speedup_ci95",
        "speedup_ci_estimator",
        "adaptive_overhead_vs_static_ms",
        "adaptive_overhead_vs_static_pct",
        "paired_static_vs_fp32",
        "paired_adaptive_vs_fp32",
        "paired_adaptive_vs_static",
    ):
        assert agg[key] is None, f"Expected suppressed field '{key}' to be None, got {agg[key]!r}"


def test_adaptive_reevaluation_comparability_fault_injection_and_reliability_separation() -> None:
    """Prove every cross-session config/pairing anomaly fails comparability and suppresses pooled stats."""
    common_kw = {
        "model_name": "vit_b_16",
        "batch_size": 32,
        "low_precision": "bf16_amp",
        "margin_threshold": 0.02,
        "expected_num_sessions": 3,
        "expected_trials_per_session": 4,
    }

    # 0. Clean comparable multi-session run passes and emits pooled speedups/CIs/paired stats
    clean = _make_clean_adaptive_sessions()
    agg_clean = _aggregate_adaptive_reevaluation(clean, **common_kw, seed=42)
    assert agg_clean["comparability_valid"] is True
    assert agg_clean["comparability_status"] == "PASS"
    assert agg_clean["pooled_estimates_status"] == "valid"
    assert agg_clean["expected_num_sessions"] == 3
    assert agg_clean["expected_trials_per_session"] == 4
    assert agg_clean["comparability_discrepancies"] == []
    assert agg_clean["reliability_consistency"]["status"] == "CONSISTENT"
    assert agg_clean["cross_session_reliability_consistent"] is True
    assert agg_clean["adaptive_speedup_vs_matched_fp32"] == pytest.approx(1613.75 / 656.25, rel=1e-3)
    assert agg_clean["adaptive_speedup_ci95"] is not None
    assert agg_clean["paired_adaptive_vs_fp32"] is not None

    # 1. Fault: TF32 matmul flipped in session 1
    f_tf32_mm = _make_clean_adaptive_sessions()
    f_tf32_mm[1]["tf32_state"]["tf32_matmul_allowed"] = True
    r_tf32_mm = _aggregate_adaptive_reevaluation(f_tf32_mm, **common_kw)
    _assert_pooled_estimates_suppressed(r_tf32_mm)
    assert any(d["field"] == "tf32_matmul_allowed" for d in r_tf32_mm["comparability_discrepancies"])

    # 2. Fault: TF32 cuDNN flipped in session 2
    f_tf32_cd = _make_clean_adaptive_sessions()
    f_tf32_cd[2]["tf32_state"]["tf32_cudnn_allowed"] = True
    r_tf32_cd = _aggregate_adaptive_reevaluation(f_tf32_cd, **common_kw)
    _assert_pooled_estimates_suppressed(r_tf32_cd)
    assert any(d["field"] == "tf32_cudnn_allowed" for d in r_tf32_cd["comparability_discrepancies"])

    # 3. Fault: timing_subset_fingerprint mismatch in session 2
    f_fp = _make_clean_adaptive_sessions()
    f_fp[2]["timing_subset_fingerprint"] = "deadbeefcafebabe"
    r_fp = _aggregate_adaptive_reevaluation(f_fp, **common_kw)
    _assert_pooled_estimates_suppressed(r_fp)
    assert any(d["field"] == "timing_subset_fingerprint" for d in r_fp["comparability_discrepancies"])

    # 4-7. Faults: model, batch_size, low_precision, margin_threshold mismatch across sessions
    for field_name, bad_val in (
        ("model", "resnet50"),
        ("batch_size", 16),
        ("low_precision", "fp16_amp"),
        ("margin_threshold", 0.05),
    ):
        f_cfg = _make_clean_adaptive_sessions()
        f_cfg[1][field_name] = bad_val
        r_cfg = _aggregate_adaptive_reevaluation(f_cfg, **common_kw)
        _assert_pooled_estimates_suppressed(r_cfg)
        assert any(d["field"] == field_name for d in r_cfg["comparability_discrepancies"]), field_name

    # 8. Fault: duplicate session_id across two sessions
    f_dup_sid = _make_clean_adaptive_sessions()
    f_dup_sid[1]["session_id"] = f_dup_sid[0]["session_id"]
    for tr in f_dup_sid[1]["trials"]:
        tr["session_id"] = f_dup_sid[0]["session_id"]
    r_dup_sid = _aggregate_adaptive_reevaluation(f_dup_sid, **common_kw)
    _assert_pooled_estimates_suppressed(r_dup_sid)
    assert any(d["reason"] == "duplicate_session_id" for d in r_dup_sid["comparability_discrepancies"])

    # 9. Fault: missing session_id
    f_miss_sid = _make_clean_adaptive_sessions()
    f_miss_sid[2]["session_id"] = ""
    r_miss_sid = _aggregate_adaptive_reevaluation(f_miss_sid, **common_kw)
    _assert_pooled_estimates_suppressed(r_miss_sid)
    assert any(
        d["field"] == "session_id" and d["reason"] == "missing_required_field"
        for d in r_miss_sid["comparability_discrepancies"]
    )

    # 10. Fault: duplicate trial_index on adaptive policy in session 1
    f_dup_tr = _make_clean_adaptive_sessions()
    adapt_trials = [t for t in f_dup_tr[1]["trials"] if t["policy"] == "adaptive_bf16_amp_margin_0.02"]
    f_dup_tr[1]["trials"].append(copy.deepcopy(adapt_trials[0]))
    r_dup_tr = _aggregate_adaptive_reevaluation(f_dup_tr, **common_kw)
    _assert_pooled_estimates_suppressed(r_dup_tr)
    assert any(d["reason"] == "duplicate_trial_index" for d in r_dup_tr["comparability_discrepancies"])

    # 11. Fault: missing trial_index gap (drop trial_index=1 from ALL policies in session 0)
    f_gap = _make_clean_adaptive_sessions()
    f_gap[0]["trials"] = [t for t in f_gap[0]["trials"] if t["trial_index"] != 1]
    r_gap = _aggregate_adaptive_reevaluation(f_gap, **common_kw)
    _assert_pooled_estimates_suppressed(r_gap)
    assert any(d["reason"] == "missing_expected_trial_indices" for d in r_gap["comparability_discrepancies"])

    # 12. Fault: incomplete 3-way pairing (drop trial_index=3 for adaptive only in session 0)
    f_pair = _make_clean_adaptive_sessions()
    f_pair[0]["trials"] = [
        t
        for t in f_pair[0]["trials"]
        if not (t["policy"] == "adaptive_bf16_amp_margin_0.02" and t["trial_index"] == 3)
    ]
    r_pair = _aggregate_adaptive_reevaluation(f_pair, **common_kw)
    _assert_pooled_estimates_suppressed(r_pair)
    assert any(d["reason"] == "incomplete_trial_pairing" for d in r_pair["comparability_discrepancies"])

    # 13. Fault: missing required fields in ALL sessions (two None values must NOT pass as equal!)
    f_missing = _make_clean_adaptive_sessions()
    for sess in f_missing:
        sess["timing_subset_fingerprint"] = None
        del sess["tf32_state"]
    r_missing = _aggregate_adaptive_reevaluation(f_missing, **common_kw)
    _assert_pooled_estimates_suppressed(r_missing)
    missing_fields = {d["field"] for d in r_missing["comparability_discrepancies"] if d["reason"] == "missing_required_field"}
    assert {"timing_subset_fingerprint", "tf32_state", "tf32_matmul_allowed", "tf32_cudnn_allowed"}.issubset(missing_fields)

    # 14. Strict separation: config & pairing IDENTICAL, but observed reliability_250 differs across sessions
    f_rel_diff = _make_clean_adaptive_sessions()
    f_rel_diff[2]["reliability_250"]["adaptive_bf16_amp_margin_0.02"]["residual_top1_flips_vs_fp32"] = 1
    f_rel_diff[2]["reliability_250"]["adaptive_bf16_amp_margin_0.02"]["residual_disagreement_rate_vs_fp32"] = 1 / 250
    audit_sep = validate_adaptive_reeval_sessions(
        f_rel_diff,
        expected_model="vit_b_16",
        expected_batch_size=32,
        expected_low_precision="bf16_amp",
        expected_margin_threshold=0.02,
        expected_num_sessions=3,
        expected_trials_per_session=4,
    )
    assert audit_sep["comparability_valid"] is True
    assert audit_sep["status"] == "PASS"
    assert audit_sep["reliability_consistency"]["status"] == "INCONSISTENT"
    assert audit_sep["reliability_consistency"]["consistent"] is False
    assert any(
        d["session_id"] == "reeval_vit_b_16_s2" and d["field"] == "residual_top1_flips_vs_fp32"
        for d in audit_sep["reliability_consistency"]["discrepancies"]
    )
    agg_sep = _aggregate_adaptive_reevaluation(f_rel_diff, **common_kw)
    assert agg_sep["comparability_valid"] is True
    assert agg_sep["cross_session_reliability_consistent"] is False
    assert agg_sep["reliability_consistency"]["status"] == "INCONSISTENT"


def test_historical_adaptive_reevaluation_marks_missing_metadata_unverifiable_and_catches_faults() -> None:
    """Historical adaptive records lacking per-session TF32/fingerprints/expected counts must be UNVERIFIABLE (never PASS)."""
    exp_g_path = REPO_ROOT / "results" / "baseline_stability" / "exp_g_baseline_stability.json"
    if not exp_g_path.exists():
        pytest.skip("Published baseline_stability artifact not present")

    payload = json.loads(exp_g_path.read_text(encoding="utf-8"))
    for model_key in ("vit_b_16", "resnet50"):
        entry = payload["adaptive_reevaluation"][model_key]
        audit = audit_historical_adaptive_reevaluation(entry)
        assert audit["historical_legacy_schema"] is True
        assert audit["present_checks_valid"] is True
        assert audit["status"] == "UNVERIFIABLE"
        assert audit["comparability_valid"] is False
        for missing_key in (
            "sessions",
            "expected_num_sessions",
            "expected_trials_per_session",
            "per_session_tf32_state",
            "per_session_fingerprints",
            "per_session_reliability_250",
        ):
            assert missing_key in audit["unverifiable_fields"]
        assert audit["reliability_consistency"]["status"] == "UNVERIFIABLE"
        assert audit["reliability_consistency"]["consistent"] is None

    # Fault-inject a broken pairing into a deep copy of historical vit_b_16 -> must FAIL (not UNVERIFIABLE)
    broken = copy.deepcopy(payload["adaptive_reevaluation"]["vit_b_16"])
    broken["per_session_trials"] = [
        tr
        for tr in broken["per_session_trials"]
        if not (tr["session_id"] == "reeval_vit_b_16_s1" and tr["policy"] == "strict_fp32" and tr["trial_index"] == 9)
    ]
    bad_audit = audit_historical_adaptive_reevaluation(broken)
    assert bad_audit["status"] == "FAIL"
    assert bad_audit["present_checks_valid"] is False
    assert bad_audit["comparability_valid"] is False
    assert any(d["reason"] == "incomplete_trial_pairing" for d in bad_audit["discrepancies"])

    # Historical Phase 2.2-style entry with `sessions` present but no expected count metadata -> UNVERIFIABLE (never PASS)
    p22_sessions = _make_clean_adaptive_sessions()
    for s in p22_sessions:
        del s["expected_trials_per_session"]
    p22_entry = {
        "model": "vit_b_16",
        "batch_size": 32,
        "low_precision": "bf16_amp",
        "margin_threshold": 0.02,
        "num_sessions": 3,
        "sessions": p22_sessions,
    }
    p22_audit = audit_historical_adaptive_reevaluation(p22_entry)
    assert p22_audit["status"] == "UNVERIFIABLE"
    assert p22_audit["comparability_valid"] is False
    assert p22_audit["present_checks_valid"] is True
    assert set(p22_audit["unverifiable_fields"]) == {"expected_num_sessions", "expected_trials_per_session"}


def _assert_report_and_fig20_suppressed(entry: dict, tmp_dir: Path) -> None:
    fake_exp_g = {
        "primary_model": "vit_b_16",
        "primary_batch_size": 32,
        "primary_analysis": {
            "num_sessions": 3,
            "total_trials": 30,
            "condition_summaries": {},
            "paired_comparisons": {},
            "regression_audit": {"overall_status": "PASS"},
        },
        "adaptive_reevaluation": {"vit_b_16": entry},
    }
    figs = plot_adaptive_controlled_reeval(fake_exp_g, tmp_dir / "figs")
    assert figs == []
    report_path = _write_markdown_report(
        input_dir=tmp_dir,
        figures=[],
        env=None,
        exp_a=None,
        exp_b=None,
        exp_c=None,
        exp_d=None,
        exp_e=None,
        exp_g=fake_exp_g,
    )
    txt = report_path.read_text(encoding="utf-8")
    assert "*Suppressed (non-comparable," in txt
    assert "Pooled speedups, confidence intervals, and paired statistics suppressed" in txt
    assert "1610.00" not in txt
    assert "2.46" not in txt


def test_report_and_figure20_suppress_non_comparable_adaptive_entries(tmp_path: Path) -> None:
    """Confirm non-comparable adaptive entries never emit pooled speedups in report.md or Figure 20."""
    bad_sessions = _make_clean_adaptive_sessions()
    bad_sessions[1]["tf32_state"]["tf32_matmul_allowed"] = True
    suppressed_entry = _aggregate_adaptive_reevaluation(
        bad_sessions,
        model_name="vit_b_16",
        batch_size=32,
        low_precision="bf16_amp",
        margin_threshold=0.02,
        expected_num_sessions=3,
        expected_trials_per_session=4,
    )
    _assert_report_and_fig20_suppressed(suppressed_entry, tmp_path)


def test_strict_fp32_protocol_rejects_uniform_tf32_across_all_aggregation_entrypoints(tmp_path: Path) -> None:
    """Uniform TF32=True across ALL sessions MUST fail strict FP32 validation in adaptive, Exp G, and Exp G6."""
    common_kw = {
        "model_name": "vit_b_16",
        "batch_size": 32,
        "low_precision": "bf16_amp",
        "margin_threshold": 0.02,
        "expected_num_sessions": 3,
        "expected_trials_per_session": 4,
    }

    # 1. Adaptive re-evaluation: ALL 3 sessions identically enable tf32_matmul_allowed=True
    for idx, tf32_field in enumerate(("tf32_matmul_allowed", "tf32_cudnn_allowed")):
        sess_all_tf32 = _make_clean_adaptive_sessions()
        for s in sess_all_tf32:
            s["tf32_state"][tf32_field] = True
        agg = _aggregate_adaptive_reevaluation(sess_all_tf32, **common_kw)
        _assert_pooled_estimates_suppressed(agg)
        proto_issues = [
            d for d in agg["comparability_discrepancies"] if d["reason"] == "strict_fp32_tf32_enabled" and d["field"] == tf32_field
        ]
        assert len(proto_issues) == 3, tf32_field
        _assert_report_and_fig20_suppressed(agg, tmp_path / f"adaptive_{idx}")

    # 2. Defense-in-depth: pre-aggregated valid dict mutated to uniform TF32=True still blocked by report & Figure 20
    clean_agg = _aggregate_adaptive_reevaluation(_make_clean_adaptive_sessions(), **common_kw)
    assert clean_agg["comparability_valid"] is True
    mutated = copy.deepcopy(clean_agg)
    for s in mutated["sessions"]:
        s["tf32_state"]["tf32_matmul_allowed"] = True
        s["tf32_state"]["tf32_cudnn_allowed"] = True
    _assert_report_and_fig20_suppressed(mutated, tmp_path / "mutated_tf32")

    # 3. Experiment G / G6 shared multisession validator: ALL sessions & conditions identically enable TF32
    thr = RegressionThresholds(min_trials_per_condition=5)
    for tf32_field in ("tf32_matmul_allowed", "tf32_cudnn_allowed"):
        ms_tf32 = _make_clean_multisession_fixture()
        for sess in ms_tf32:
            for cdict in sess["condition_configs"].values():
                cdict[tf32_field] = True
        ra = _aggregate_multisession_core(ms_tf32, thresholds=thr, seed=42, is_gpu_run=True)["regression_audit"]
        assert ra["overall_status"] == "FAIL"
        assert ra["comparability_valid"] is False
        by_chk = {c["check_name"]: c for c in ra["checks"]}
        assert by_chk["execution_configuration_consistency"]["status"] == "FAIL"
        assert any(
            d["reason"] == "strict_fp32_tf32_enabled" and d["field"] == tf32_field
            for d in ra["configuration_discrepancies"]
        )

    # 4. Standalone evaluate_performance_stability (single-session fallback): uniform TF32=True fails
    single_inp = _base_valid_inputs()
    for cdict in single_inp["condition_configs"].values():
        cdict["tf32_matmul_allowed"] = True
    single_rep = evaluate_performance_stability(**single_inp)
    assert single_rep["overall_status"] == "FAIL"
    assert single_rep["comparability_valid"] is False
    assert any(d["reason"] == "strict_fp32_tf32_enabled" for d in single_rep["configuration_discrepancies"])

    # 5. Legacy-schema adaptive record with per_session_tf32_state all True -> FAIL (not PASS / UNVERIFIABLE)
    legacy_with_tf32 = {
        "model": "vit_b_16",
        "batch_size": 32,
        "low_precision": "bf16_amp",
        "margin_threshold": 0.02,
        "num_sessions": 3,
        "timing_subset_fingerprint": "b5c2a9a9694fba17",
        "per_session_trials": [tr for s in _make_clean_adaptive_sessions() for tr in s["trials"]],
        "per_session_tf32_state": {
            f"reeval_vit_b_16_s{i}": {"tf32_matmul_allowed": True, "tf32_cudnn_allowed": False}
            for i in range(3)
        },
    }
    leg_audit = audit_historical_adaptive_reevaluation(legacy_with_tf32)
    assert leg_audit["status"] == "FAIL"
    assert leg_audit["comparability_valid"] is False
    assert any(d["reason"] == "strict_fp32_tf32_enabled" for d in leg_audit["discrepancies"])


def test_expected_trial_and_session_counts_block_pooled_report_and_figure20(tmp_path: Path) -> None:
    """Verify exact expected session & trial counts (never inferred from max trial_index) gate all formal outputs."""
    common_kw = {
        "model_name": "vit_b_16",
        "batch_size": 32,
        "low_precision": "bf16_amp",
        "margin_threshold": 0.02,
        "expected_num_sessions": 3,
        "expected_trials_per_session": 4,
    }

    # Scenario 1: All 3 policies simultaneously missing the last trial (trial_index=3) in session 1
    s_drop_one = _make_clean_adaptive_sessions(num_sessions=3, num_trials=4)
    s_drop_one[1]["trials"] = [t for t in s_drop_one[1]["trials"] if t["trial_index"] != 3]
    agg_1 = _aggregate_adaptive_reevaluation(s_drop_one, **common_kw)
    _assert_pooled_estimates_suppressed(agg_1)
    assert sum(1 for d in agg_1["comparability_discrepancies"] if d["reason"] == "missing_expected_trial_indices") == 3
    _assert_report_and_fig20_suppressed(agg_1, tmp_path / "case1_all3_policies_missing_last")

    # Scenario 2: ALL sessions simultaneously missing the last trial across ALL 3 policies (max observed index=2, expected=4)
    s_drop_all = _make_clean_adaptive_sessions(num_sessions=3, num_trials=4)
    for sess in s_drop_all:
        sess["trials"] = [t for t in sess["trials"] if t["trial_index"] != 3]
    agg_2 = _aggregate_adaptive_reevaluation(s_drop_all, **common_kw)
    _assert_pooled_estimates_suppressed(agg_2)
    assert sum(1 for d in agg_2["comparability_discrepancies"] if d["reason"] == "missing_expected_trial_indices") == 9
    _assert_report_and_fig20_suppressed(agg_2, tmp_path / "case2_all_sessions_missing_last")

    # Scenario 3: An entire expected session is missing (only 2 sessions observed vs expected_num_sessions=3)
    s_miss_sess = _make_clean_adaptive_sessions(num_sessions=3, num_trials=4)[:2]
    agg_3 = _aggregate_adaptive_reevaluation(s_miss_sess, **common_kw)
    _assert_pooled_estimates_suppressed(agg_3)
    assert any(
        d["reason"] == "session_count_mismatch" and d["observed"] == 2 and d["expected"] == 3
        for d in agg_3["comparability_discrepancies"]
    )
    _assert_report_and_fig20_suppressed(agg_3, tmp_path / "case3_missing_session")

    # Scenario 4: Extra out-of-range trial (trial_index=4 added to all 3 policies in session 0 when expected=0..3)
    s_extra = _make_clean_adaptive_sessions(num_sessions=3, num_trials=4)
    for pol, lat in (
        ("strict_fp32", 1612.0),
        ("static_bf16_amp", 639.0),
        ("adaptive_bf16_amp_margin_0.02", 655.0),
    ):
        s_extra[0]["trials"].append(
            {
                "session_id": s_extra[0]["session_id"],
                "model": "vit_b_16",
                "batch_size": 32,
                "policy": pol,
                "trial_index": 4,
                "execution_position": 99,
                "latency_ms": lat,
            }
        )
    agg_4 = _aggregate_adaptive_reevaluation(s_extra, **common_kw)
    _assert_pooled_estimates_suppressed(agg_4)
    assert sum(1 for d in agg_4["comparability_discrepancies"] if d["reason"] == "unexpected_extra_trial_indices") == 3
    _assert_report_and_fig20_suppressed(agg_4, tmp_path / "case4_extra_trial")

    # Scenario 5: Omitting expected counts MUST NOT infer from observed len(sessions) or max(trial_index)
    s_no_meta = _make_clean_adaptive_sessions(num_sessions=2, num_trials=3)
    for sess in s_no_meta:
        del sess["expected_trials_per_session"]
    no_exp_audit = validate_adaptive_reeval_sessions(
        s_no_meta,
        expected_model="vit_b_16",
        expected_batch_size=32,
        expected_low_precision="bf16_amp",
        expected_margin_threshold=0.02,
    )
    assert no_exp_audit["comparability_valid"] is False
    missing_cfg = {d["field"] for d in no_exp_audit["discrepancies"] if d["reason"] == "missing_required_field"}
    assert {"expected_num_sessions", "expected_trials_per_session"}.issubset(missing_cfg)

    # Scenario 6: Defense-in-depth — mutated pre-aggregated JSON for all 4 faults still blocked in report & Figure 20
    clean_valid = _aggregate_adaptive_reevaluation(_make_clean_adaptive_sessions(), **common_kw)
    assert clean_valid["comparability_valid"] is True

    m_drop_all = copy.deepcopy(clean_valid)
    for sess in m_drop_all["sessions"]:
        sess["trials"] = [t for t in sess["trials"] if t["trial_index"] != 3]
    _assert_report_and_fig20_suppressed(m_drop_all, tmp_path / "mutated_drop_all")

    m_miss_sess = copy.deepcopy(clean_valid)
    m_miss_sess["sessions"] = m_miss_sess["sessions"][:2]
    _assert_report_and_fig20_suppressed(m_miss_sess, tmp_path / "mutated_miss_sess")
