"""Observable confidence signals computed strictly from low-precision model outputs."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SUPPORTED_SIGNALS = ("margin", "max_prob", "neg_entropy", "logit_gap")


def compute_confidence_signal_torch(logits: torch.Tensor, signal: str = "margin") -> torch.Tensor:
    """Compute per-sample observable confidence score on device (higher = more confident).

    All signals share a monotone convention: `score < threshold` triggers FP32 fallback.
    """
    sig = signal.lower().strip()
    x = logits.float()
    if sig == "margin":
        probs = F.softmax(x, dim=-1)
        top2 = torch.topk(probs, k=min(2, x.shape[-1]), dim=-1).values
        if top2.shape[-1] == 1:
            return top2[:, 0]
        return top2[:, 0] - top2[:, 1]
    if sig == "max_prob":
        probs = F.softmax(x, dim=-1)
        return probs.max(dim=-1).values
    if sig == "neg_entropy":
        log_p = F.log_softmax(x, dim=-1)
        p = log_p.exp()
        # Negative Shannon entropy in (-log C, 0]: closer to 0 = lower uncertainty = higher confidence
        return torch.sum(p * log_p, dim=-1)
    if sig == "logit_gap":
        top2 = torch.topk(x, k=min(2, x.shape[-1]), dim=-1).values
        if top2.shape[-1] == 1:
            return top2[:, 0]
        return top2[:, 0] - top2[:, 1]
    raise ValueError(f"Unknown confidence signal '{signal}'. Supported: {SUPPORTED_SIGNALS}")


def compute_confidence_signal_np(logits: np.ndarray, signal: str = "margin") -> np.ndarray:
    """NumPy float64 implementation of observable confidence signals (higher = more confident)."""
    sig = signal.lower().strip()
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D logits [N, C], got shape {x.shape}")

    if sig == "logit_gap":
        if x.shape[1] < 2:
            return x[:, 0]
        part = np.partition(x, -2, axis=1)
        return part[:, -1] - part[:, -2]

    shifted = x - np.max(x, axis=1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_p = shifted - lse
    p = np.exp(log_p)

    if sig == "margin":
        if x.shape[1] < 2:
            return p[:, 0]
        part = np.partition(p, -2, axis=1)
        return part[:, -1] - part[:, -2]
    if sig == "max_prob":
        return np.max(p, axis=1)
    if sig == "neg_entropy":
        return np.sum(p * log_p, axis=1)

    raise ValueError(f"Unknown confidence signal '{signal}'. Supported: {SUPPORTED_SIGNALS}")


def evaluate_signal_discriminative_power(
    confidence_scores: np.ndarray,
    is_flip: np.ndarray,
) -> dict[str, float | int | None]:
    """Evaluate how well uncertainty (-confidence_score) ranks actual FP32-vs-low-precision flips.

    Returns exact Mann-Whitney AUROC and Average Precision (AP) without external sklearn dependency.
    """
    scores = np.asarray(confidence_scores, dtype=np.float64)
    y = np.asarray(is_flip, dtype=bool)
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return {
            "num_samples": int(y.size),
            "num_flips": n_pos,
            "auroc": None,
            "average_precision": None,
            "mean_score_flips": float(np.mean(scores[y])) if n_pos > 0 else None,
            "mean_score_agreements": float(np.mean(scores[~y])) if n_neg > 0 else None,
        }

    # Uncertainty score: higher = more likely to flip
    uncertainty = -scores
    order = np.argsort(-uncertainty, kind="mergesort")
    y_sorted = y[order]

    # Exact AUROC via rank-sum with tie handling (scipy.stats.rankdata)
    from scipy.stats import rankdata

    ranks = rankdata(uncertainty)
    rank_sum_pos = float(np.sum(ranks[y]))
    auroc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    # Exact Average Precision (step-wise precision at positive ranks)
    cum_tp = np.cumsum(y_sorted)
    ranks_1 = np.arange(1, y.size + 1, dtype=np.float64)
    prec_at_k = cum_tp / ranks_1
    ap = float(np.sum(prec_at_k[y_sorted]) / n_pos)

    return {
        "num_samples": int(y.size),
        "num_flips": n_pos,
        "auroc": float(auroc),
        "average_precision": ap,
        "mean_score_flips": float(np.mean(scores[y])),
        "mean_score_agreements": float(np.mean(scores[~y])),
    }
