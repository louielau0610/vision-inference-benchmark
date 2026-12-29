"""Confidence-aware adaptive precision inference engine, signals, and statistical calibration."""

from vision_bench.adaptive.calibration import (
    CalibratedThresholdResult,
    PolicyEvalMetrics,
    StratifiedSplit,
    calibrate_risk_aware_threshold,
    clopper_pearson_ci,
    clopper_pearson_upper,
    evaluate_offline_policy,
    stratified_calibration_eval_split,
)
from vision_bench.adaptive.engine import (
    AdaptiveBatchOutput,
    AdaptiveDatasetTiming,
    AdaptivePrecisionEngine,
)
from vision_bench.adaptive.signals import (
    SUPPORTED_SIGNALS,
    compute_confidence_signal_np,
    compute_confidence_signal_torch,
    evaluate_signal_discriminative_power,
)

__all__ = [
    "SUPPORTED_SIGNALS",
    "AdaptiveBatchOutput",
    "AdaptiveDatasetTiming",
    "AdaptivePrecisionEngine",
    "CalibratedThresholdResult",
    "PolicyEvalMetrics",
    "StratifiedSplit",
    "calibrate_risk_aware_threshold",
    "clopper_pearson_ci",
    "clopper_pearson_upper",
    "compute_confidence_signal_np",
    "compute_confidence_signal_torch",
    "evaluate_offline_policy",
    "evaluate_signal_discriminative_power",
    "stratified_calibration_eval_split",
]
