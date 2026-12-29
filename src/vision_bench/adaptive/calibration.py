"""Stratified calibration/evaluation splitting and risk-aware threshold calibration."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

from vision_bench.metrics.stats import wilson_ci
from vision_bench.provenance import fingerprint_strings


@dataclass(frozen=True)
class StratifiedSplit:
    """Reproducible disjoint stratified split into calibration and held-out evaluation sets."""

    seed: int
    calibration_fraction: float
    total_samples: int
    cal_indices: list[int]
    eval_indices: list[int]
    cal_fingerprint: str
    eval_fingerprint: str
    per_class_counts: dict[str, dict[str, int]]

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "calibration_fraction": self.calibration_fraction,
            "total_samples": self.total_samples,
            "num_cal": len(self.cal_indices),
            "num_eval": len(self.eval_indices),
            "cal_fingerprint": self.cal_fingerprint,
            "eval_fingerprint": self.eval_fingerprint,
            "per_class_counts": self.per_class_counts,
        }


def stratified_calibration_eval_split(
    labels: list[int] | np.ndarray,
    sample_ids: list[str],
    calibration_fraction: float = 0.30,
    seed: int = 42,
) -> StratifiedSplit:
    """Create a deterministic, disjoint, class-stratified calibration/evaluation split."""
    if not (0.05 <= calibration_fraction <= 0.90):
        raise ValueError(f"calibration_fraction must be in [0.05, 0.90], got {calibration_fraction}")
    n = len(sample_ids)
    y = np.asarray(labels, dtype=np.int64)
    if y.shape != (n,):
        raise ValueError(f"labels length ({len(y)}) must match sample_ids ({n})")

    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, cls_id in enumerate(y.tolist()):
        by_class[cls_id].append(idx)

    rng = random.Random(seed)
    cal_idx: list[int] = []
    eval_idx: list[int] = []
    per_class: dict[str, dict[str, int]] = {}

    for cls_id in sorted(by_class.keys()):
        idxs = list(by_class[cls_id])
        rng.shuffle(idxs)
        n_cls = len(idxs)
        n_cal = max(1, min(n_cls - 1, int(round(n_cls * calibration_fraction)))) if n_cls >= 2 else n_cls
        cal_part = idxs[:n_cal]
        eval_part = idxs[n_cal:]
        cal_idx.extend(cal_part)
        eval_idx.extend(eval_part)
        per_class[str(cls_id)] = {"total": n_cls, "cal": len(cal_part), "eval": len(eval_part)}

    cal_idx.sort()
    eval_idx.sort()
    if set(cal_idx).intersection(set(eval_idx)):
        raise RuntimeError("Calibration and evaluation splits overlap.")

    return StratifiedSplit(
        seed=seed,
        calibration_fraction=calibration_fraction,
        total_samples=n,
        cal_indices=cal_idx,
        eval_indices=eval_idx,
        cal_fingerprint=fingerprint_strings([sample_ids[i] for i in cal_idx]),
        eval_fingerprint=fingerprint_strings([sample_ids[i] for i in eval_idx]),
        per_class_counts=per_class,
    )


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound for binomial proportion."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    # Upper bound solves P(Bin(n, p) <= k) = alpha  =>  Beta(k+1, n-k) quantile at 1 - alpha
    return float(scipy_stats.beta.ppf(1.0 - alpha, k + 1, n - k))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson confidence interval."""
    if n <= 0:
        return 0.0, 1.0
    low = 0.0 if k <= 0 else float(scipy_stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k >= n else float(scipy_stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return low, high


@dataclass
class PolicyEvalMetrics:
    """Complete reliability and fallback-efficiency evaluation of one adaptive policy on a split."""

    policy_name: str
    policy_family: str
    signal: str
    threshold: float | None
    oracle_only: bool
    split_name: str
    num_samples: int
    fallback_count: int
    fallback_rate: float
    fallback_rate_wilson_low: float
    fallback_rate_wilson_high: float
    static_disagreement_count: int
    static_disagreement_rate: float
    residual_disagreement_count: int
    residual_disagreement_rate: float
    residual_disagreement_wilson_low: float
    residual_disagreement_wilson_high: float
    residual_disagreement_cp_upper95: float
    absolute_disagreement_reduction: float
    relative_disagreement_reduction: float | None
    flip_detection_recall: float | None
    flip_detection_precision: float | None
    fp32_top1_accuracy: float | None
    static_low_top1_accuracy: float | None
    policy_top1_accuracy: float | None
    policy_top5_accuracy: float | None
    accuracy_delta_vs_static_low: float | None
    accuracy_delta_vs_fp32: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_offline_policy(
    *,
    policy_name: str,
    policy_family: str,
    signal: str,
    threshold: float | None,
    oracle_only: bool,
    split_name: str,
    fp32_logits: np.ndarray,
    low_logits: np.ndarray,
    fallback_mask: np.ndarray,
    labels: np.ndarray | None = None,
) -> PolicyEvalMetrics:
    """Evaluate an adaptive precision policy given its boolean fallback decision mask."""
    fp32 = np.asarray(fp32_logits, dtype=np.float64)
    low = np.asarray(low_logits, dtype=np.float64)
    mask = np.asarray(fallback_mask, dtype=bool)
    n, num_classes = fp32.shape
    if low.shape != fp32.shape or mask.shape != (n,):
        raise ValueError("Shape mismatch in evaluate_offline_policy")

    fp32_top1 = np.argmax(fp32, axis=1)
    low_top1 = np.argmax(low, axis=1)
    policy_logits = np.where(mask[:, None], fp32, low)
    policy_top1 = np.argmax(policy_logits, axis=1)

    static_flips = low_top1 != fp32_top1
    residual_flips = policy_top1 != fp32_top1

    fb_cnt = int(np.sum(mask))
    fb_rate = fb_cnt / n if n > 0 else 0.0
    fb_lo, fb_hi = wilson_ci(fb_cnt, n)

    static_cnt = int(np.sum(static_flips))
    static_rate = static_cnt / n if n > 0 else 0.0

    res_cnt = int(np.sum(residual_flips))
    res_rate = res_cnt / n if n > 0 else 0.0
    res_lo, res_hi = wilson_ci(res_cnt, n)
    res_cp_up = clopper_pearson_upper(res_cnt, n, alpha=0.05)

    abs_red = static_rate - res_rate
    rel_red = ((static_cnt - res_cnt) / static_cnt) if static_cnt > 0 else None

    caught = int(np.sum(static_flips & mask))
    recall = (caught / static_cnt) if static_cnt > 0 else None
    precision = (caught / fb_cnt) if fb_cnt > 0 else None

    fp32_acc = static_acc = pol_acc = pol_top5 = delta_low = delta_fp32 = None
    if labels is not None:
        y = np.asarray(labels, dtype=np.int64)
        fp32_acc = float(np.mean(fp32_top1 == y))
        static_acc = float(np.mean(low_top1 == y))
        pol_acc = float(np.mean(policy_top1 == y))
        k = min(5, num_classes)
        pol_topk = np.argsort(-policy_logits, axis=1)[:, :k]
        pol_top5 = float(np.mean(np.any(pol_topk == y[:, None], axis=1)))
        delta_low = pol_acc - static_acc
        delta_fp32 = pol_acc - fp32_acc

    return PolicyEvalMetrics(
        policy_name=policy_name,
        policy_family=policy_family,
        signal=signal,
        threshold=threshold,
        oracle_only=oracle_only,
        split_name=split_name,
        num_samples=n,
        fallback_count=fb_cnt,
        fallback_rate=float(fb_rate),
        fallback_rate_wilson_low=fb_lo,
        fallback_rate_wilson_high=fb_hi,
        static_disagreement_count=static_cnt,
        static_disagreement_rate=float(static_rate),
        residual_disagreement_count=res_cnt,
        residual_disagreement_rate=float(res_rate),
        residual_disagreement_wilson_low=res_lo,
        residual_disagreement_wilson_high=res_hi,
        residual_disagreement_cp_upper95=res_cp_up,
        absolute_disagreement_reduction=float(abs_red),
        relative_disagreement_reduction=float(rel_red) if rel_red is not None else None,
        flip_detection_recall=float(recall) if recall is not None else None,
        flip_detection_precision=float(precision) if precision is not None else None,
        fp32_top1_accuracy=fp32_acc,
        static_low_top1_accuracy=static_acc,
        policy_top1_accuracy=pol_acc,
        policy_top5_accuracy=pol_top5,
        accuracy_delta_vs_static_low=delta_low,
        accuracy_delta_vs_fp32=delta_fp32,
    )


@dataclass
class CalibratedThresholdResult:
    """Result of calibration-only risk-constrained threshold selection (Policy D)."""

    signal: str
    target_epsilon: float
    calibration_n: int
    selected_threshold: float
    cal_fallback_rate: float
    cal_empirical_disagreement_rate: float
    cal_empirical_disagreement_count: int
    cal_cp_upper95: float
    cal_wilson_upper95: float
    empirical_constraint_satisfied: bool
    statistical_upper_bound_status: str  # "certified_95", "statistically_unresolved", or "infeasible"
    min_achievable_cp_upper95_at_zero_errors: float
    cp95_feasible: bool
    cp95_certified_threshold: float | None
    cp95_certified_fallback_rate: float | None
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calibrate_risk_aware_threshold(
    cal_scores: np.ndarray,
    cal_is_flip: np.ndarray,
    target_epsilon: float,
    signal: str = "margin",
) -> CalibratedThresholdResult:
    """Select the lowest-cost threshold on calibration split satisfying empirical risk <= epsilon.

    Strictly distinguishes:
    1) Empirical constraint satisfaction: (residual flips / n_cal) <= epsilon
    2) Finite-sample 95% Clopper-Pearson upper confidence bound <= epsilon.
       Zero observed flips on finite n_cal NEVER implies zero true risk!
    """
    scores = np.asarray(cal_scores, dtype=np.float64)
    flips = np.asarray(cal_is_flip, dtype=bool)
    n = int(scores.size)
    if n == 0:
        raise ValueError("Calibration split is empty.")

    min_zero_cp = clopper_pearson_upper(0, n, alpha=0.05)

    # Candidate thresholds: -inf (no fallback), every observed score + small eps (tight step), and +inf (full fallback)
    unique_scores = np.unique(scores)
    eps_bump = 1e-9
    candidates = [float("-inf")]
    for s in unique_scores:
        candidates.append(float(s + eps_bump))
    candidates.append(float("inf"))

    def _to_finite(val: float) -> float:
        if np.isneginf(val):
            return float(np.min(scores) - 1.0)
        if np.isposinf(val):
            return float(np.max(scores) + 1.0)
        return float(val)

    best: tuple[float, float, int, float] | None = None
    best_cp95: tuple[float, float] | None = None
    for tau in candidates:
        mask = scores < tau
        res_flips = int(np.sum(flips & (~mask)))
        emp_rate = res_flips / n
        fb_rate = float(np.mean(mask))
        if best is None and emp_rate <= target_epsilon + 1e-12:
            best = (tau, fb_rate, res_flips, emp_rate)
        if best_cp95 is None and clopper_pearson_upper(res_flips, n, alpha=0.05) <= target_epsilon + 1e-12:
            best_cp95 = (_to_finite(tau), fb_rate)
        if best is not None and (best_cp95 is not None or min_zero_cp > target_epsilon + 1e-12):
            break

    if best is None:
        tau, fb_rate, res_flips, emp_rate = float("inf"), 1.0, 0, 0.0
    else:
        tau, fb_rate, res_flips, emp_rate = best

    cp_up = clopper_pearson_upper(res_flips, n, alpha=0.05)
    _, wilson_up = wilson_ci(res_flips, n)

    if cp_up <= target_epsilon + 1e-12:
        stat_status = "certified_95"
        note = (
            f"Exact 95% Clopper-Pearson upper bound ({cp_up * 100:.3f}%) <= epsilon ({target_epsilon * 100:.3f}%)."
        )
    elif min_zero_cp > target_epsilon + 1e-12:
        stat_status = "statistically_unresolved"
        note = (
            f"Empirical risk ({emp_rate * 100:.3f}%) <= epsilon ({target_epsilon * 100:.3f}%), "
            f"but n_cal={n} cannot statistically certify 95% upper bound <= {target_epsilon * 100:.3f}% "
            f"(minimum possible 95% Clopper-Pearson upper bound at 0 errors is {min_zero_cp * 100:.3f}%)."
        )
    else:
        stat_status = "statistically_unresolved"
        note = (
            f"Empirical risk ({emp_rate * 100:.3f}%) <= epsilon, while 95% Clopper-Pearson upper bound "
            f"({cp_up * 100:.3f}%) exceeds epsilon ({target_epsilon * 100:.3f}%)."
        )

    finite_tau = _to_finite(tau)

    return CalibratedThresholdResult(
        signal=signal,
        target_epsilon=float(target_epsilon),
        calibration_n=n,
        selected_threshold=finite_tau,
        cal_fallback_rate=fb_rate,
        cal_empirical_disagreement_rate=float(emp_rate),
        cal_empirical_disagreement_count=res_flips,
        cal_cp_upper95=cp_up,
        cal_wilson_upper95=wilson_up,
        empirical_constraint_satisfied=(emp_rate <= target_epsilon + 1e-12),
        statistical_upper_bound_status=stat_status,
        min_achievable_cp_upper95_at_zero_errors=min_zero_cp,
        cp95_feasible=(best_cp95 is not None),
        cp95_certified_threshold=best_cp95[0] if best_cp95 is not None else None,
        cp95_certified_fallback_rate=best_cp95[1] if best_cp95 is not None else None,
        note=note,
    )
