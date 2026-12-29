"""Statistical summarization, bootstrap confidence intervals, and paired tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import stats as scipy_stats


@dataclass
class LatencySummary:
    """Comprehensive statistical summary of latency or throughput measurements."""

    n_samples: int
    mean: float
    median: float
    std: float
    min: float
    max: float
    p95: float
    p99: float
    ci95_low: float | None
    ci95_high: float | None
    ci_method: str
    quantile_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def bootstrap_ci(
    values: Sequence[float],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    """Compute a reproducible percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 3:
        return None, None
    if float(np.std(arr)) == 0.0:
        val = float(stat_fn(arr))
        return val, val

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    resamples = arr[indices]
    if stat_fn is np.mean:
        stats = np.mean(resamples, axis=1)
    elif stat_fn is np.median:
        stats = np.median(resamples, axis=1)
    else:
        stats = np.array([float(stat_fn(row)) for row in resamples], dtype=np.float64)

    alpha = (1.0 - ci) / 2.0
    low = float(np.quantile(stats, alpha))
    high = float(np.quantile(stats, 1.0 - alpha))
    return low, high


def summarize_samples(
    samples: Sequence[float],
    seed: int = 42,
    n_resamples: int = 2000,
) -> LatencySummary:
    """Compute location, spread, tail quantiles, and bootstrap 95% CI with sample-size caveats."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot summarize an empty sample sequence.")

    n = int(arr.size)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    p95_val = float(np.percentile(arr, 95))
    p99_val = float(np.percentile(arr, 99))

    if n >= 3:
        ci_low, ci_high = bootstrap_ci(arr, stat_fn=np.mean, n_resamples=n_resamples, seed=seed)
        ci_method = f"percentile_bootstrap_{n_resamples}"
    else:
        ci_low, ci_high = None, None
        ci_method = "insufficient_samples_n_lt_3"

    warnings: list[str] = []
    if n < 20:
        warnings.append(
            f"n={n} < 20: P95 estimate has high sampling variance and approaches sample max"
        )
    if n < 100:
        warnings.append(
            f"n={n} < 100: P99 estimate is extrapolated from tail order statistics; interpret cautiously"
        )
    quantile_warning = "; ".join(warnings) if warnings else None

    return LatencySummary(
        n_samples=n,
        mean=mean_val,
        median=median_val,
        std=std_val,
        min=min_val,
        max=max_val,
        p95=p95_val,
        p99=p99_val,
        ci95_low=ci_low,
        ci95_high=ci_high,
        ci_method=ci_method,
        quantile_warning=quantile_warning,
    )


def paired_difference_ci(
    reference: Sequence[float],
    candidate: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float | None]:
    """Paired bootstrap 95% CI on mean(candidate - reference) and relative percent delta."""
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError(f"Paired arrays must match in shape, got {ref.shape} vs {cand.shape}")

    diff = cand - ref
    mean_diff = float(np.mean(diff))
    ci_low, ci_high = bootstrap_ci(diff, stat_fn=np.mean, n_resamples=n_resamples, seed=seed)
    ref_mean = float(np.mean(ref))
    rel_pct = (mean_diff / ref_mean * 100.0) if abs(ref_mean) > 1e-12 else None
    return {
        "n_pairs": int(ref.size),
        "mean_diff": mean_diff,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "relative_change_pct": rel_pct,
    }


def mcnemar_exact_pvalue(
    ref_correct: Sequence[bool] | np.ndarray,
    cand_correct: Sequence[bool] | np.ndarray,
) -> dict[str, float | int]:
    """Exact two-sided McNemar test for paired binary classification accuracy changes."""
    r = np.asarray(ref_correct, dtype=bool)
    c = np.asarray(cand_correct, dtype=bool)
    if r.shape != c.shape:
        raise ValueError(f"Shape mismatch in McNemar test: {r.shape} vs {c.shape}")

    b = int(np.sum(r & (~c)))  # reference right, candidate wrong
    c_cnt = int(np.sum((~r) & c))  # reference wrong, candidate right
    n_discordant = b + c_cnt
    if n_discordant == 0:
        p_val = 1.0
    else:
        p_val = float(scipy_stats.binomtest(k=min(b, c_cnt), n=n_discordant, p=0.5).pvalue)
    return {
        "ref_right_cand_wrong": b,
        "ref_wrong_cand_right": c_cnt,
        "discordant_pairs": n_discordant,
        "p_value": p_val,
    }


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))
