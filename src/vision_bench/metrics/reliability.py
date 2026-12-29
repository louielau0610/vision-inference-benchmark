"""Numerical consistency, prediction agreement, and confidence-margin flip analysis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from vision_bench.metrics.stats import mcnemar_exact_pvalue, wilson_ci


@dataclass
class ConfidenceBinMetric:
    """Flip rate and numerical divergence within a single FP32 confidence margin bin."""

    bin_label: str
    bin_low: float
    bin_high: float
    count: int
    flip_count: int
    flip_rate: float
    flip_rate_ci95_low: float
    flip_rate_ci95_high: float
    mean_kl_divergence: float
    mean_logit_mae: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReliabilityReport:
    """Paired numerical & prediction reliability comparison relative to FP32 reference."""

    num_samples: int
    is_real_dataset: bool
    ref_top1_accuracy: float | None
    cand_top1_accuracy: float | None
    top1_accuracy_delta: float | None
    ref_top5_accuracy: float | None
    cand_top5_accuracy: float | None
    top5_accuracy_delta: float | None
    top1_agreement: float
    top1_flip_count: int
    top1_flip_rate: float
    top1_flip_rate_ci95_low: float
    top1_flip_rate_ci95_high: float
    top5_overlap_mean: float
    logit_mae: float
    logit_max_abs_error: float
    logit_rmse: float
    cosine_similarity_mean: float
    cosine_similarity_min: float
    kl_divergence_mean: float
    kl_divergence_max: float
    mcnemar: dict[str, float | int] | None = None
    confidence_bins: list[ConfidenceBinMetric] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["confidence_bins"] = [b.to_dict() for b in self.confidence_bins]
        return d


def _log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    shifted = x - np.max(x, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - log_sum_exp


def compare_logits_and_predictions(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    labels: Sequence[int] | np.ndarray | None = None,
    is_real_dataset: bool = True,
    confidence_bins: Sequence[float] = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.01),
) -> ReliabilityReport:
    """Compute paired numerical consistency and confidence-stratified flip rates vs FP32."""
    ref = np.asarray(ref_logits, dtype=np.float64)
    cand = np.asarray(cand_logits, dtype=np.float64)
    if ref.ndim != 2 or cand.ndim != 2 or ref.shape != cand.shape:
        raise ValueError(f"Expected matching 2D logit arrays, got {ref.shape} and {cand.shape}")

    n, num_classes = ref.shape
    abs_diff = np.abs(cand - ref)
    per_sample_mae = np.mean(abs_diff, axis=1)
    logit_mae = float(np.mean(abs_diff))
    logit_max_abs_error = float(np.max(abs_diff))
    logit_rmse = float(np.sqrt(np.mean((cand - ref) ** 2)))

    # Per-sample cosine similarity
    ref_norm = np.linalg.norm(ref, axis=1)
    cand_norm = np.linalg.norm(cand, axis=1)
    denom = np.maximum(ref_norm * cand_norm, 1e-12)
    cos_sim = np.sum(ref * cand, axis=1) / denom
    cos_sim = np.clip(cos_sim, -1.0, 1.0)

    # Stable KL(P_ref || P_cand)
    log_p_ref = _log_softmax_f64(ref)
    log_p_cand = _log_softmax_f64(cand)
    p_ref = np.exp(log_p_ref)
    kl_per_sample = np.sum(p_ref * (log_p_ref - log_p_cand), axis=1)
    kl_per_sample = np.maximum(kl_per_sample, 0.0)

    # Top-1 and Top-5 predictions
    ref_top1 = np.argmax(ref, axis=1)
    cand_top1 = np.argmax(cand, axis=1)
    flips = ref_top1 != cand_top1
    flip_count = int(np.sum(flips))
    flip_rate = float(flip_count / n) if n > 0 else 0.0
    agreement = 1.0 - flip_rate
    flip_ci_low, flip_ci_high = wilson_ci(flip_count, n)

    k = min(5, num_classes)
    ref_topk = np.argsort(-ref, axis=1)[:, :k]
    cand_topk = np.argsort(-cand, axis=1)[:, :k]
    overlaps = [len(set(ref_topk[i]).intersection(set(cand_topk[i]))) / k for i in range(n)]
    top5_overlap_mean = float(np.mean(overlaps))

    # Accuracy metrics (strictly restricted to real labeled datasets)
    ref_top1_acc: float | None = None
    cand_top1_acc: float | None = None
    top1_delta: float | None = None
    ref_top5_acc: float | None = None
    cand_top5_acc: float | None = None
    top5_delta: float | None = None
    mcnemar_res: dict[str, float | int] | None = None

    if labels is not None and is_real_dataset:
        y = np.asarray(labels, dtype=np.int64)
        if y.shape != (n,):
            raise ValueError(f"Expected labels of shape ({n},), got {y.shape}")
        ref_correct_1 = ref_top1 == y
        cand_correct_1 = cand_top1 == y
        ref_top1_acc = float(np.mean(ref_correct_1))
        cand_top1_acc = float(np.mean(cand_correct_1))
        top1_delta = cand_top1_acc - ref_top1_acc

        ref_correct_5 = np.any(ref_topk == y[:, None], axis=1)
        cand_correct_5 = np.any(cand_topk == y[:, None], axis=1)
        ref_top5_acc = float(np.mean(ref_correct_5))
        cand_top5_acc = float(np.mean(cand_correct_5))
        top5_delta = cand_top5_acc - ref_top5_acc
        mcnemar_res = mcnemar_exact_pvalue(ref_correct_1, cand_correct_1)

    # Confidence margin grouping: top1_prob - top2_prob from FP32 probabilities
    sorted_probs = np.sort(p_ref, axis=1)
    margins = sorted_probs[:, -1] - sorted_probs[:, -2] if num_classes >= 2 else sorted_probs[:, -1]

    bins_out: list[ConfidenceBinMetric] = []
    edges = list(confidence_bins)
    for idx in range(len(edges) - 1):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        mask = (margins >= lo) & (margins < hi)
        cnt = int(np.sum(mask))
        hi_disp = min(1.0, hi)
        label = f"[{lo:.1f}, {hi_disp:.1f})" if idx < len(edges) - 2 else f"[{lo:.1f}, {hi_disp:.1f}]"
        if cnt == 0:
            bins_out.append(
                ConfidenceBinMetric(
                    bin_label=label,
                    bin_low=lo,
                    bin_high=hi_disp,
                    count=0,
                    flip_count=0,
                    flip_rate=0.0,
                    flip_rate_ci95_low=0.0,
                    flip_rate_ci95_high=0.0,
                    mean_kl_divergence=0.0,
                    mean_logit_mae=0.0,
                )
            )
            continue
        b_flips = int(np.sum(flips[mask]))
        b_rate = b_flips / cnt
        b_lo, b_hi = wilson_ci(b_flips, cnt)
        bins_out.append(
            ConfidenceBinMetric(
                bin_label=label,
                bin_low=lo,
                bin_high=hi_disp,
                count=cnt,
                flip_count=b_flips,
                flip_rate=float(b_rate),
                flip_rate_ci95_low=b_lo,
                flip_rate_ci95_high=b_hi,
                mean_kl_divergence=float(np.mean(kl_per_sample[mask])),
                mean_logit_mae=float(np.mean(per_sample_mae[mask])),
            )
        )

    return ReliabilityReport(
        num_samples=n,
        is_real_dataset=is_real_dataset,
        ref_top1_accuracy=ref_top1_acc,
        cand_top1_accuracy=cand_top1_acc,
        top1_accuracy_delta=top1_delta,
        ref_top5_accuracy=ref_top5_acc,
        cand_top5_accuracy=cand_top5_acc,
        top5_accuracy_delta=top5_delta,
        top1_agreement=agreement,
        top1_flip_count=flip_count,
        top1_flip_rate=flip_rate,
        top1_flip_rate_ci95_low=flip_ci_low,
        top1_flip_rate_ci95_high=flip_ci_high,
        top5_overlap_mean=top5_overlap_mean,
        logit_mae=logit_mae,
        logit_max_abs_error=logit_max_abs_error,
        logit_rmse=logit_rmse,
        cosine_similarity_mean=float(np.mean(cos_sim)),
        cosine_similarity_min=float(np.min(cos_sim)),
        kl_divergence_mean=float(np.mean(kl_per_sample)),
        kl_divergence_max=float(np.max(kl_per_sample)),
        mcnemar=mcnemar_res,
        confidence_bins=bins_out,
    )
