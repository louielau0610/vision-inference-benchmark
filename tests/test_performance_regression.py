"""Pure CPU/statistical tests for Stage F analysis and Stage G performance regression detection."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from vision_bench.benchmarks.exp_g_stability import _aggregate_multisession_core
from vision_bench.metrics.stability import (
    RegressionThresholds,
    analyze_execution_order_effect,
    block_bootstrap_paired_diff,
    block_bootstrap_paired_ratio_ci,
    evaluate_performance_stability,
    fit_exploratory_latency_regression,
    flag_outliers_and_sensitivity,
    paired_ratio_of_means_ci,
    summarize_stability_series,
)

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
