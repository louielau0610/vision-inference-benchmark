"""Stage F statistical stability analysis and Stage G performance regression detection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

from vision_bench.metrics.stats import bootstrap_ci, summarize_samples


@dataclass
class StabilitySummary:
    """Extended distribution summary including CV, IQR, quantiles, and 95% bootstrap CI."""

    n_samples: int
    mean: float
    median: float
    std: float
    cv_pct: float
    iqr: float
    q25: float
    q75: float
    p50: float
    p95: float
    p99: float
    min: float
    max: float
    ci95_low: float | None
    ci95_high: float | None
    ci_method: str
    quantile_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_stability_series(
    values: Sequence[float],
    *,
    seed: int = 42,
    n_resamples: int = 2000,
) -> StabilitySummary:
    """Compute location, spread (std, CV%, IQR), tail quantiles, and 95% bootstrap CI."""
    base = summarize_samples(values, seed=seed, n_resamples=n_resamples)
    arr = np.asarray(values, dtype=np.float64)
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    iqr = float(q75 - q25)
    cv_pct = (base.std / base.mean * 100.0) if abs(base.mean) > 1e-12 else 0.0
    return StabilitySummary(
        n_samples=base.n_samples,
        mean=base.mean,
        median=base.median,
        std=base.std,
        cv_pct=cv_pct,
        iqr=iqr,
        q25=q25,
        q75=q75,
        p50=base.median,
        p95=base.p95,
        p99=base.p99,
        min=base.min,
        max=base.max,
        ci95_low=base.ci95_low,
        ci95_high=base.ci95_high,
        ci_method=base.ci_method,
        quantile_warning=base.quantile_warning,
    )


def flag_outliers_and_sensitivity(
    values: Sequence[float],
    *,
    mad_z_threshold: float = 3.5,
    iqr_multiplier: float = 3.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Pre-declared outlier flagging (never silently removes data; reports full + sensitivity)."""
    arr = np.asarray(values, dtype=np.float64)
    full = summarize_stability_series(arr, seed=seed)

    if arr.size < 4:
        return {
            "rule": f"modified_z_gt_{mad_z_threshold}_or_tukey_{iqr_multiplier}x_iqr",
            "flagged_indices": [],
            "flagged_values": [],
            "num_flagged": 0,
            "full_sample": full.to_dict(),
            "sensitivity_excluding_flagged": full.to_dict(),
            "note": "n < 4; outlier flagging skipped and all raw samples retained.",
        }

    med = float(np.median(arr))
    abs_dev = np.abs(arr - med)
    mad = float(np.median(abs_dev))

    if mad > 1e-12:
        mod_z = 0.67448975 * (arr - med) / mad
        mask = np.abs(mod_z) > mad_z_threshold
        rule_used = f"modified_z_score_abs_gt_{mad_z_threshold} (MAD={mad:.4f})"
    else:
        q25, q75 = np.percentile(arr, [25, 75])
        iqr = float(q75 - q25)
        if iqr > 1e-12:
            mask = (arr < q25 - iqr_multiplier * iqr) | (arr > q75 + iqr_multiplier * iqr)
            rule_used = f"tukey_fence_{iqr_multiplier}x_iqr (IQR={iqr:.4f}; MAD=0)"
        else:
            mask = np.zeros(arr.size, dtype=bool)
            rule_used = "zero_dispersion_no_outliers"

    flagged_idx = [int(i) for i in np.where(mask)[0]]
    flagged_vals = [float(arr[i]) for i in flagged_idx]
    kept = arr[~mask]
    sens = (
        summarize_stability_series(kept, seed=seed).to_dict()
        if kept.size > 0 and len(flagged_idx) > 0
        else full.to_dict()
    )

    return {
        "rule": rule_used,
        "exclusion_rationale": (
            "All raw trials are retained in primary estimates. Flagged points are reported "
            "separately in a sensitivity check to assess robustness to transient OS/GPU spikes."
        ),
        "flagged_indices": flagged_idx,
        "flagged_values": flagged_vals,
        "num_flagged": len(flagged_idx),
        "full_sample": full.to_dict(),
        "sensitivity_excluding_flagged": sens,
    }


def block_bootstrap_paired_diff(
    session_pairs: dict[str, tuple[Sequence[float], Sequence[float]]],
    *,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified within-session paired bootstrap preserving randomized-block structure.

    Reports per-session means/diffs, pooled paired difference & relative % delta,
    within-session vs. between-session variation, and explicit small-session caveats.
    """
    if not session_pairs:
        raise ValueError("session_pairs must contain at least one session.")

    rng = np.random.default_rng(seed)
    per_session: dict[str, dict[str, Any]] = {}
    session_diffs_list: list[np.ndarray] = []
    session_refs_list: list[np.ndarray] = []
    session_cands_list: list[np.ndarray] = []
    session_means_ref: list[float] = []
    session_means_cand: list[float] = []
    session_means_diff: list[float] = []
    within_vars_ref: list[float] = []
    within_vars_cand: list[float] = []

    for sid, (ref_seq, cand_seq) in sorted(session_pairs.items()):
        ref = np.asarray(ref_seq, dtype=np.float64)
        cand = np.asarray(cand_seq, dtype=np.float64)
        if ref.shape != cand.shape or ref.size == 0:
            raise ValueError(f"Session '{sid}' paired arrays must be non-empty and same shape.")
        diff = cand - ref
        ref_m = float(np.mean(ref))
        cand_m = float(np.mean(cand))
        diff_m = float(np.mean(diff))
        rel_pct = (diff_m / ref_m * 100.0) if abs(ref_m) > 1e-12 else 0.0
        d_lo, d_hi = bootstrap_ci(diff, stat_fn=np.mean, n_resamples=n_resamples, ci=ci, seed=seed)

        per_session[sid] = {
            "n_pairs": int(ref.size),
            "ref_mean": ref_m,
            "ref_std": float(np.std(ref, ddof=1)) if ref.size > 1 else 0.0,
            "cand_mean": cand_m,
            "cand_std": float(np.std(cand, ddof=1)) if cand.size > 1 else 0.0,
            "mean_diff": diff_m,
            "relative_diff_pct": rel_pct,
            "diff_ci95_low": d_lo,
            "diff_ci95_high": d_hi,
        }
        session_diffs_list.append(diff)
        session_refs_list.append(ref)
        session_cands_list.append(cand)
        session_means_ref.append(ref_m)
        session_means_cand.append(cand_m)
        session_means_diff.append(diff_m)
        if ref.size > 1:
            within_vars_ref.append(float(np.var(ref, ddof=1)))
            within_vars_cand.append(float(np.var(cand, ddof=1)))

    all_ref = np.concatenate(session_refs_list)
    all_cand = np.concatenate(session_cands_list)
    all_diff = np.concatenate(session_diffs_list)
    pooled_ref_mean = float(np.mean(all_ref))
    pooled_cand_mean = float(np.mean(all_cand))
    pooled_diff_mean = float(np.mean(all_diff))
    pooled_rel_pct = (
        (pooled_diff_mean / pooled_ref_mean * 100.0) if abs(pooled_ref_mean) > 1e-12 else 0.0
    )

    # Stratified block bootstrap: resample pairs WITH replacement within each session stratum
    boot_diffs = np.empty(n_resamples, dtype=np.float64)
    boot_rels = np.empty(n_resamples, dtype=np.float64)
    total_n = int(all_ref.size)
    for b in range(n_resamples):
        sum_diff = 0.0
        sum_ref = 0.0
        for ref, diff in zip(session_refs_list, session_diffs_list, strict=True):
            idx = rng.integers(0, ref.size, size=ref.size)
            sum_diff += float(np.sum(diff[idx]))
            sum_ref += float(np.sum(ref[idx]))
        boot_diffs[b] = sum_diff / total_n
        boot_rels[b] = (sum_diff / sum_ref * 100.0) if abs(sum_ref) > 1e-12 else 0.0

    alpha = (1.0 - ci) / 2.0
    diff_lo = float(np.quantile(boot_diffs, alpha))
    diff_hi = float(np.quantile(boot_diffs, 1.0 - alpha))
    rel_lo = float(np.quantile(boot_rels, alpha))
    rel_hi = float(np.quantile(boot_rels, 1.0 - alpha))

    n_sessions = len(session_pairs)
    between_ref_std = float(np.std(session_means_ref, ddof=1)) if n_sessions > 1 else 0.0
    between_cand_std = float(np.std(session_means_cand, ddof=1)) if n_sessions > 1 else 0.0
    between_diff_std = float(np.std(session_means_diff, ddof=1)) if n_sessions > 1 else 0.0
    within_ref_std = float(np.sqrt(np.mean(within_vars_ref))) if within_vars_ref else 0.0
    within_cand_std = float(np.sqrt(np.mean(within_vars_cand))) if within_vars_cand else 0.0

    # Paired Wilcoxon / t-test p-value (descriptive statistical significance on pooled pairs)
    p_value: float | None = None
    if all_diff.size >= 3 and float(np.std(all_diff)) > 1e-12:
        p_value = float(scipy_stats.ttest_1samp(all_diff, 0.0).pvalue)
    elif all_diff.size >= 3:
        p_value = 1.0 if abs(pooled_diff_mean) <= 1e-12 else 0.0

    session_caveat: str | None = None
    if n_sessions < 5:
        session_caveat = (
            f"Only {n_sessions} independent session(s) observed; stratified bootstrap captures "
            "within-session paired uncertainty, while between-session generalization remains "
            "constrained by small session count."
        )

    return {
        "n_sessions": n_sessions,
        "total_pairs": total_n,
        "pooled_ref_mean": pooled_ref_mean,
        "pooled_cand_mean": pooled_cand_mean,
        "pooled_diff_mean": pooled_diff_mean,
        "pooled_diff_ci95_low": diff_lo,
        "pooled_diff_ci95_high": diff_hi,
        "pooled_relative_diff_pct": pooled_rel_pct,
        "pooled_relative_diff_ci95_low_pct": rel_lo,
        "pooled_relative_diff_ci95_high_pct": rel_hi,
        "statistically_significant_95": bool((diff_lo > 0.0) or (diff_hi < 0.0)),
        "paired_t_pvalue": p_value,
        "between_session_ref_std": between_ref_std,
        "between_session_cand_std": between_cand_std,
        "between_session_diff_std": between_diff_std,
        "within_session_ref_std": within_ref_std,
        "within_session_cand_std": within_cand_std,
        "per_session": per_session,
        "session_uncertainty_note": session_caveat,
    }


def analyze_execution_order_effect(trial_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Quantify monotonic association between execution position / elapsed time and latency."""
    pos_vals: list[float] = []
    elapsed_vals: list[float] = []
    lat_vals: list[float] = []

    for rec in trial_records:
        lat = rec.get("latency_ms")
        pos = rec.get("execution_position")
        elap = rec.get("elapsed_s")
        if lat is None or pos is None:
            continue
        pos_vals.append(float(pos))
        lat_vals.append(float(lat))
        if elap is not None:
            elapsed_vals.append(float(elap))

    n = len(lat_vals)
    if n < 4 or float(np.std(lat_vals)) <= 1e-12 or float(np.std(pos_vals)) <= 1e-12:
        return {
            "n_observations": n,
            "position_spearman_rho": None,
            "position_spearman_p": None,
            "position_slope_ms_per_step": None,
            "elapsed_spearman_rho": None,
            "elapsed_spearman_p": None,
            "note": "Insufficient variance or sample count to estimate execution-order drift.",
        }

    rho_pos, p_pos = scipy_stats.spearmanr(pos_vals, lat_vals)
    slope_pos = float(np.polyfit(pos_vals, lat_vals, 1)[0])

    rho_elap: float | None = None
    p_elap: float | None = None
    if len(elapsed_vals) == n and float(np.std(elapsed_vals)) > 1e-12:
        r_e, p_e = scipy_stats.spearmanr(elapsed_vals, lat_vals)
        rho_elap = float(r_e) if np.isfinite(r_e) else None
        p_elap = float(p_e) if np.isfinite(p_e) else None

    return {
        "n_observations": n,
        "position_spearman_rho": float(rho_pos) if np.isfinite(rho_pos) else None,
        "position_spearman_p": float(p_pos) if np.isfinite(p_pos) else None,
        "position_slope_ms_per_step": slope_pos,
        "elapsed_spearman_rho": rho_elap,
        "elapsed_spearman_p": p_elap,
    }


def fit_exploratory_latency_regression(
    trial_records: Sequence[dict[str, Any]],
    *,
    reference_condition: str | None = None,
) -> dict[str, Any]:
    """Fit exploratory OLS regression: latency ~ condition + position + elapsed + telemetry + session.

    Explicitly separates descriptive statistical association from causal attribution.
    """
    caveat = (
        "Exploratory descriptive association only. Hardware telemetry covariates (SM clock, "
        "temperature, power draw) may be post-treatment mediators or co-determined with workload "
        "conditions; regression coefficients must not be interpreted as causal effects."
    )
    rows = [r for r in trial_records if r.get("latency_ms") is not None and r.get("condition") is not None]
    if len(rows) < 6:
        return {
            "status": "insufficient_data",
            "n_observations": len(rows),
            "causal_caveat": caveat,
        }

    y = np.array([float(r["latency_ms"]) for r in rows], dtype=np.float64)
    conditions = sorted({str(r["condition"]) for r in rows})
    ref_cond = reference_condition if reference_condition in conditions else conditions[0]
    sessions = sorted({str(r.get("session_id", "s0")) for r in rows})
    ref_sess = sessions[0]

    feature_names: list[str] = ["intercept"]
    cols: list[np.ndarray] = [np.ones(len(rows), dtype=np.float64)]
    skipped_features: list[str] = []

    def _maybe_add(name: str, col: np.ndarray) -> None:
        if not np.all(np.isfinite(col)):
            skipped_features.append(f"{name}(non_finite_or_missing)")
            return
        if float(np.std(col)) <= 1e-12:
            skipped_features.append(f"{name}(constant)")
            return
        # Check rank increase to avoid singular/collinear columns
        candidate = np.column_stack([*cols, col])
        if np.linalg.matrix_rank(candidate) > len(cols):
            feature_names.append(name)
            cols.append(col)
        else:
            skipped_features.append(f"{name}(collinear)")

    for cond in conditions:
        if cond == ref_cond:
            continue
        _maybe_add(f"condition[{cond}]", np.array([1.0 if str(r["condition"]) == cond else 0.0 for r in rows]))

    for numeric_key in ("execution_position", "elapsed_s", "sm_clock_mhz", "temperature_c", "power_draw_w"):
        raw_vals = [r.get(numeric_key) for r in rows]
        if all(v is not None for v in raw_vals):
            _maybe_add(numeric_key, np.array([float(v) for v in raw_vals], dtype=np.float64))
        else:
            skipped_features.append(f"{numeric_key}(missing_values)")

    for sess in sessions:
        if sess == ref_sess:
            continue
        _maybe_add(f"session[{sess}]", np.array([1.0 if str(r.get("session_id", "s0")) == sess else 0.0 for r in rows]))

    X = np.column_stack(cols)
    n_obs, n_params = X.shape
    if n_obs <= n_params:
        return {
            "status": "insufficient_degrees_of_freedom",
            "n_observations": n_obs,
            "n_parameters": n_params,
            "causal_caveat": caveat,
        }

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    resid = y - y_hat
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    dof = n_obs - n_params
    adj_r2 = 1.0 - (1.0 - r2) * (n_obs - 1) / dof if dof > 0 else r2

    sigma2 = ss_res / dof if dof > 0 else 0.0
    xtx_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(0.0, np.diag(xtx_inv) * sigma2))

    coef_table: list[dict[str, Any]] = []
    for name, b_val, se_val in zip(feature_names, beta, se, strict=True):
        if se_val > 1e-12:
            t_stat = float(b_val / se_val)
            p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=dof))
        else:
            t_stat = 0.0
            p_val = 1.0
        coef_table.append(
            {
                "feature": name,
                "coef": float(b_val),
                "std_err": float(se_val),
                "t_stat": t_stat,
                "p_value": p_val,
            }
        )

    return {
        "status": "ok",
        "analysis_type": "exploratory_descriptive_association",
        "reference_condition": ref_cond,
        "reference_session": ref_sess,
        "n_observations": n_obs,
        "n_parameters": n_params,
        "degrees_of_freedom": dof,
        "r_squared": r2,
        "adj_r_squared": adj_r2,
        "residual_std_ms": float(np.sqrt(sigma2)),
        "coefficients": coef_table,
        "skipped_features": skipped_features,
        "causal_caveat": caveat,
    }


# =============================================================================
# Stage G — Lightweight, Configurable Performance Regression Detection
# =============================================================================

@dataclass
class RegressionThresholds:
    """Configurable thresholds separating statistical significance from practical tolerance."""

    fp32_drift_warn_pct: float = 5.0
    fp32_drift_fail_pct: float = 10.0
    max_trial_cv_warn_pct: float = 5.0
    max_trial_cv_fail_pct: float = 15.0
    max_cross_session_spread_warn_pct: float = 5.0
    max_cross_session_spread_fail_pct: float = 12.0
    min_telemetry_coverage_warn: float = 0.90
    min_telemetry_coverage_fail: float = 0.70
    max_clock_drop_warn_pct: float = 10.0
    max_clock_drop_fail_pct: float = 20.0
    min_trials_per_condition: int = 10
    max_logit_abs_diff_fail: float = 1e-4
    min_top1_agreement_fail: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RegressionCheckResult:
    """Structured machine-readable outcome for a single stability/regression check."""

    check_name: str
    status: str  # "PASS", "WARN", "FAIL", "INCONCLUSIVE"
    metric: str
    observed_value: Any
    reference_value: Any
    configured_threshold: Any
    statistically_significant: bool | None
    practically_significant: bool | None
    evidence: str
    suggested_diagnostic_action: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_performance_stability(
    *,
    condition_summaries: dict[str, dict[str, Any]],
    reference_condition: str,
    paired_comparisons: dict[str, dict[str, Any]],
    condition_configs: dict[str, dict[str, Any]],
    parity_checks: dict[str, dict[str, Any]],
    telemetry_coverage_ratio: float | None,
    clock_observations_mhz: Sequence[float] | None,
    reference_clock_mhz: float | None = None,
    thresholds: RegressionThresholds | None = None,
    is_gpu_hardware_run: bool = True,
) -> dict[str, Any]:
    """Run all 8 Stage G performance stability and regression checks."""
    thr = thresholds or RegressionThresholds()
    checks: list[RegressionCheckResult] = []

    # 1. Sample size sufficiency
    min_n = min((int(s.get("n_samples", 0)) for s in condition_summaries.values()), default=0)
    if min_n < 3:
        checks.append(
            RegressionCheckResult(
                check_name="sample_size_sufficiency",
                status="INCONCLUSIVE",
                metric="min_trials_per_condition",
                observed_value=min_n,
                reference_value=thr.min_trials_per_condition,
                configured_threshold={"min_trials": thr.min_trials_per_condition},
                statistically_significant=None,
                practically_significant=None,
                evidence=f"Minimum trial count across conditions is {min_n} (< 3; CIs unavailable).",
                suggested_diagnostic_action=f"Increase trial count to >= {thr.min_trials_per_condition} per condition.",
            )
        )
    elif min_n < thr.min_trials_per_condition:
        checks.append(
            RegressionCheckResult(
                check_name="sample_size_sufficiency",
                status="WARN",
                metric="min_trials_per_condition",
                observed_value=min_n,
                reference_value=thr.min_trials_per_condition,
                configured_threshold={"min_trials": thr.min_trials_per_condition},
                statistically_significant=None,
                practically_significant=None,
                evidence=f"Observed {min_n} trials/condition (below configured minimum {thr.min_trials_per_condition}).",
                suggested_diagnostic_action="Collect full main-study sample size before drawing final conclusions.",
            )
        )
    else:
        checks.append(
            RegressionCheckResult(
                check_name="sample_size_sufficiency",
                status="PASS",
                metric="min_trials_per_condition",
                observed_value=min_n,
                reference_value=thr.min_trials_per_condition,
                configured_threshold={"min_trials": thr.min_trials_per_condition},
                statistically_significant=None,
                practically_significant=False,
                evidence=f"All conditions have >= {min_n} valid trials (threshold {thr.min_trials_per_condition}).",
                suggested_diagnostic_action="None required.",
            )
        )

    # 2. Execution configuration consistency
    inconsistent_fields: list[str] = []
    if condition_configs:
        ref_cfg = condition_configs.get(reference_condition) or next(iter(condition_configs.values()))
        required_invariant_keys = [
            "model",
            "weights_version",
            "batch_size",
            "num_samples",
            "last_batch_size",
            "timing_subset_fingerprint",
            "tf32_matmul_allowed",
            "tf32_cudnn_allowed",
        ]
        for cname, cfg in condition_configs.items():
            for key in required_invariant_keys:
                if cfg.get(key) != ref_cfg.get(key):
                    inconsistent_fields.append(f"{cname}.{key}={cfg.get(key)!r} != {ref_cfg.get(key)!r}")
    checks.append(
        RegressionCheckResult(
            check_name="execution_configuration_consistency",
            status="FAIL" if inconsistent_fields else "PASS",
            metric="mismatched_invariant_fields",
            observed_value=len(inconsistent_fields),
            reference_value=0,
            configured_threshold={"max_mismatches": 0},
            statistically_significant=None,
            practically_significant=bool(inconsistent_fields),
            evidence=(
                "; ".join(inconsistent_fields[:5])
                if inconsistent_fields
                else "All compared conditions share identical model, weights, input subset, batching, and TF32 settings."
            ),
            suggested_diagnostic_action=(
                "Align TF32, weights, batch size, and timing subset across conditions before comparing latency."
                if inconsistent_fields
                else "None required."
            ),
        )
    )

    # 3. Numerical parity across FP32 conditions
    parity_failures: list[str] = []
    max_logit_seen = 0.0
    min_agree_seen = 1.0
    for cname, pchk in parity_checks.items():
        mad_max = float(pchk.get("max_abs_logit_diff", 0.0))
        agree = float(pchk.get("top1_agreement", 1.0))
        max_logit_seen = max(max_logit_seen, mad_max)
        min_agree_seen = min(min_agree_seen, agree)
        if mad_max > thr.max_logit_abs_diff_fail or agree < thr.min_top1_agreement_fail:
            parity_failures.append(f"{cname}(max_diff={mad_max:.2e}, agree={agree:.4f})")
    checks.append(
        RegressionCheckResult(
            check_name="numerical_parity",
            status="FAIL" if parity_failures else ("PASS" if parity_checks else "INCONCLUSIVE"),
            metric="max_abs_logit_diff_and_top1_agreement",
            observed_value={"max_abs_logit_diff": max_logit_seen, "min_top1_agreement": min_agree_seen},
            reference_value={"max_abs_logit_diff": 0.0, "min_top1_agreement": 1.0},
            configured_threshold={
                "max_logit_abs_diff_fail": thr.max_logit_abs_diff_fail,
                "min_top1_agreement_fail": thr.min_top1_agreement_fail,
            },
            statistically_significant=None,
            practically_significant=bool(parity_failures),
            evidence=(
                f"Parity violations: {', '.join(parity_failures)}"
                if parity_failures
                else f"All {len(parity_checks)} FP32 condition(s) matched reference (max_abs_diff={max_logit_seen:.2e}, min_top1_agree={min_agree_seen:.4f})."
            ),
            suggested_diagnostic_action=(
                "Inspect parameter/input dtypes, autocast scope, and TF32 flags; FP32 paths diverged."
                if parity_failures
                else "None required."
            ),
        )
    )

    # 4. FP32 baseline drift across contexts (separating statistical vs. practical significance!)
    worst_drift_pct = 0.0
    worst_drift_name = reference_condition
    worst_stat_sig = False
    drift_details: list[str] = []
    for cname, pcomp in paired_comparisons.items():
        rel = abs(float(pcomp.get("pooled_relative_diff_pct", 0.0)))
        stat_sig = bool(pcomp.get("statistically_significant_95", False))
        drift_details.append(f"{cname}:{pcomp.get('pooled_relative_diff_pct', 0.0):+.2f}%(sig={stat_sig})")
        if rel > worst_drift_pct:
            worst_drift_pct = rel
            worst_drift_name = cname
            worst_stat_sig = stat_sig

    prac_warn = worst_drift_pct >= thr.fp32_drift_warn_pct
    prac_fail = worst_drift_pct >= thr.fp32_drift_fail_pct
    if not paired_comparisons:
        drift_status = "INCONCLUSIVE"
    elif prac_fail and (worst_stat_sig or min_n >= thr.min_trials_per_condition):
        drift_status = "FAIL"
    elif prac_warn:
        drift_status = "WARN"
    else:
        drift_status = "PASS"

    checks.append(
        RegressionCheckResult(
            check_name="fp32_baseline_drift",
            status=drift_status,
            metric="max_abs_relative_latency_drift_pct",
            observed_value=round(worst_drift_pct, 3),
            reference_value=0.0,
            configured_threshold={
                "warn_pct": thr.fp32_drift_warn_pct,
                "fail_pct": thr.fp32_drift_fail_pct,
            },
            statistically_significant=worst_stat_sig if paired_comparisons else None,
            practically_significant=prac_warn,
            evidence=(
                f"Worst drift vs {reference_condition}: {worst_drift_name} ({worst_drift_pct:.2f}%, "
                f"stat_sig={worst_stat_sig}). All pairs: {', '.join(drift_details)}."
                if paired_comparisons
                else "No paired comparisons available."
            ),
            suggested_diagnostic_action=(
                "Correlate drift against GPU SM clock/power telemetry, process isolation, and torch.profiler kernels."
                if drift_status in {"WARN", "FAIL"}
                else "None required (note: small statistically significant differences below practical tolerance are acceptable)."
            ),
        )
    )

    # 5. Excessive within-condition trial variance (CV%)
    worst_cv = 0.0
    worst_cv_cond = reference_condition
    for cname, summ in condition_summaries.items():
        cv = float(summ.get("cv_pct", 0.0))
        if cv > worst_cv:
            worst_cv = cv
            worst_cv_cond = cname
    if not condition_summaries:
        cv_status = "INCONCLUSIVE"
    elif worst_cv >= thr.max_trial_cv_fail_pct:
        cv_status = "FAIL"
    elif worst_cv >= thr.max_trial_cv_warn_pct:
        cv_status = "WARN"
    else:
        cv_status = "PASS"
    checks.append(
        RegressionCheckResult(
            check_name="trial_variance",
            status=cv_status,
            metric="max_condition_cv_pct",
            observed_value=round(worst_cv, 3),
            reference_value=0.0,
            configured_threshold={
                "warn_pct": thr.max_trial_cv_warn_pct,
                "fail_pct": thr.max_trial_cv_fail_pct,
            },
            statistically_significant=None,
            practically_significant=worst_cv >= thr.max_trial_cv_warn_pct,
            evidence=f"Highest within-condition CV is {worst_cv:.2f}% on '{worst_cv_cond}'.",
            suggested_diagnostic_action=(
                "Inspect GPU clock/power/thermal trace, per-trial empty_cache(), and background host processes."
                if cv_status in {"WARN", "FAIL"}
                else "None required."
            ),
        )
    )

    # 6. Cross-session instability
    max_sessions = max((int(p.get("n_sessions", 0)) for p in paired_comparisons.values()), default=0)
    if max_sessions < 2:
        checks.append(
            RegressionCheckResult(
                check_name="cross_session_stability",
                status="INCONCLUSIVE",
                metric="max_cross_session_spread_pct",
                observed_value=None,
                reference_value=0.0,
                configured_threshold={
                    "warn_pct": thr.max_cross_session_spread_warn_pct,
                    "fail_pct": thr.max_cross_session_spread_fail_pct,
                },
                statistically_significant=None,
                practically_significant=None,
                evidence=f"Observed {max_sessions} session(s); >= 2 independent sessions required to evaluate cross-session stability.",
                suggested_diagnostic_action="Execute >= 3 independent sessions in separate processes.",
            )
        )
    else:
        worst_spread_pct = 0.0
        worst_spread_cond = reference_condition
        for cname, pcomp in paired_comparisons.items():
            per_s = pcomp.get("per_session", {})
            c_means = [float(v["cand_mean"]) for v in per_s.values() if v.get("cand_mean")]
            r_means = [float(v["ref_mean"]) for v in per_s.values() if v.get("ref_mean")]
            for lbl, ms in ((cname, c_means), (reference_condition, r_means)):
                if len(ms) >= 2 and float(np.mean(ms)) > 1e-12:
                    spread = (max(ms) - min(ms)) / float(np.mean(ms)) * 100.0
                    if spread > worst_spread_pct:
                        worst_spread_pct = spread
                        worst_spread_cond = lbl
        sess_status = (
            "FAIL"
            if worst_spread_pct >= thr.max_cross_session_spread_fail_pct
            else ("WARN" if worst_spread_pct >= thr.max_cross_session_spread_warn_pct else "PASS")
        )
        checks.append(
            RegressionCheckResult(
                check_name="cross_session_stability",
                status=sess_status,
                metric="max_cross_session_spread_pct",
                observed_value=round(worst_spread_pct, 3),
                reference_value=0.0,
                configured_threshold={
                    "warn_pct": thr.max_cross_session_spread_warn_pct,
                    "fail_pct": thr.max_cross_session_spread_fail_pct,
                },
                statistically_significant=None,
                practically_significant=worst_spread_pct >= thr.max_cross_session_spread_warn_pct,
                evidence=f"Max cross-session mean spread across {max_sessions} sessions is {worst_spread_pct:.2f}% ({worst_spread_cond}).",
                suggested_diagnostic_action=(
                    "Check ambient/thermal equilibrium between sessions and Windows power/boost state."
                    if sess_status in {"WARN", "FAIL"}
                    else "None required."
                ),
            )
        )

    # 7. Telemetry coverage gaps
    if telemetry_coverage_ratio is None:
        checks.append(
            RegressionCheckResult(
                check_name="telemetry_coverage",
                status="INCONCLUSIVE",
                metric="trial_telemetry_coverage_ratio",
                observed_value=None,
                reference_value=1.0,
                configured_threshold={
                    "warn_min": thr.min_telemetry_coverage_warn,
                    "fail_min": thr.min_telemetry_coverage_fail,
                },
                statistically_significant=None,
                practically_significant=None,
                evidence="Hardware telemetry was disabled or unavailable for this run.",
                suggested_diagnostic_action="Enable NVML telemetry collector to audit clock/power stability.",
            )
        )
    else:
        cov_status = (
            "FAIL"
            if telemetry_coverage_ratio < thr.min_telemetry_coverage_fail
            else ("WARN" if telemetry_coverage_ratio < thr.min_telemetry_coverage_warn else "PASS")
        )
        checks.append(
            RegressionCheckResult(
                check_name="telemetry_coverage",
                status=cov_status,
                metric="trial_telemetry_coverage_ratio",
                observed_value=round(float(telemetry_coverage_ratio), 4),
                reference_value=1.0,
                configured_threshold={
                    "warn_min": thr.min_telemetry_coverage_warn,
                    "fail_min": thr.min_telemetry_coverage_fail,
                },
                statistically_significant=None,
                practically_significant=telemetry_coverage_ratio < thr.min_telemetry_coverage_warn,
                evidence=f"{telemetry_coverage_ratio * 100:.1f}% of timed trials had >= 1 in-window telemetry sample.",
                suggested_diagnostic_action=(
                    "Check collector interval_ms vs. trial duration and inspect telemetry thread stalls."
                    if cov_status in {"WARN", "FAIL"}
                    else "None required."
                ),
            )
        )

    # 8. Unexpected GPU SM clock changes
    clean_clocks = [float(c) for c in (clock_observations_mhz or []) if c is not None and c > 0]
    if not clean_clocks:
        checks.append(
            RegressionCheckResult(
                check_name="clock_stability",
                status="INCONCLUSIVE",
                metric="max_sm_clock_drop_pct",
                observed_value=None,
                reference_value=reference_clock_mhz,
                configured_threshold={
                    "warn_drop_pct": thr.max_clock_drop_warn_pct,
                    "fail_drop_pct": thr.max_clock_drop_fail_pct,
                },
                statistically_significant=None,
                practically_significant=None,
                evidence="No SM clock telemetry samples available.",
                suggested_diagnostic_action="Enable NVML telemetry on CUDA hardware to monitor SM clock drops.",
            )
        )
    else:
        ref_clk = float(reference_clock_mhz) if (reference_clock_mhz and reference_clock_mhz > 0) else float(np.median(clean_clocks))
        min_clk = float(np.min(clean_clocks))
        max_clk = float(np.max(clean_clocks))
        drop_pct = max(0.0, (ref_clk - min_clk) / ref_clk * 100.0) if ref_clk > 0 else 0.0
        clk_status = (
            "FAIL"
            if drop_pct >= thr.max_clock_drop_fail_pct
            else ("WARN" if drop_pct >= thr.max_clock_drop_warn_pct else "PASS")
        )
        checks.append(
            RegressionCheckResult(
                check_name="clock_stability",
                status=clk_status,
                metric="max_sm_clock_drop_pct",
                observed_value=round(drop_pct, 3),
                reference_value=round(ref_clk, 1),
                configured_threshold={
                    "warn_drop_pct": thr.max_clock_drop_warn_pct,
                    "fail_drop_pct": thr.max_clock_drop_fail_pct,
                },
                statistically_significant=None,
                practically_significant=drop_pct >= thr.max_clock_drop_warn_pct,
                evidence=f"SM clock range [{min_clk:.0f}, {max_clk:.0f}] MHz vs. reference {ref_clk:.0f} MHz (max drop {drop_pct:.1f}%).",
                suggested_diagnostic_action=(
                    "Inspect clock_event_reasons (SW power cap / thermal slowdown) and power draw timeline."
                    if clk_status in {"WARN", "FAIL"}
                    else "None required."
                ),
            )
        )

    statuses = [c.status for c in checks]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    elif "INCONCLUSIVE" in statuses:
        overall = "INCONCLUSIVE"
    else:
        overall = "PASS"

    return {
        "overall_status": overall,
        "is_gpu_hardware_verification": bool(is_gpu_hardware_run),
        "environment_scope_note": (
            "Executed on real CUDA GPU hardware."
            if is_gpu_hardware_run
            else "CPU/synthetic logic check only — does NOT constitute real GPU performance verification."
        ),
        "thresholds": thr.to_dict(),
        "counts": {
            "PASS": statuses.count("PASS"),
            "WARN": statuses.count("WARN"),
            "FAIL": statuses.count("FAIL"),
            "INCONCLUSIVE": statuses.count("INCONCLUSIVE"),
        },
        "checks": [c.to_dict() for c in checks],
    }
