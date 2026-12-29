"""Timing, statistical summarization, and numerical reliability metrics."""

from vision_bench.metrics.reliability import (
    ConfidenceBinMetric,
    ReliabilityReport,
    compare_logits_and_predictions,
)
from vision_bench.metrics.stats import (
    LatencySummary,
    bootstrap_ci,
    mcnemar_exact_pvalue,
    paired_difference_ci,
    summarize_samples,
    wilson_ci,
)
from vision_bench.metrics.timing import (
    TrialTiming,
    configure_tf32,
    cuda_sync,
    get_peak_memory_mb,
    reset_peak_memory,
    resolve_device,
    set_deterministic_seed,
    time_inference_trial,
)

__all__ = [
    "ConfidenceBinMetric",
    "LatencySummary",
    "ReliabilityReport",
    "TrialTiming",
    "bootstrap_ci",
    "compare_logits_and_predictions",
    "configure_tf32",
    "cuda_sync",
    "get_peak_memory_mb",
    "mcnemar_exact_pvalue",
    "paired_difference_ci",
    "reset_peak_memory",
    "resolve_device",
    "set_deterministic_seed",
    "summarize_samples",
    "time_inference_trial",
    "wilson_ci",
]
