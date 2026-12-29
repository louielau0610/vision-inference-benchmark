"""Tests for Phase 3-5 adaptive precision inference, calibration, risk bounds, and FP32 weight isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from vision_bench.adaptive import (
    AdaptivePrecisionEngine,
    calibrate_risk_aware_threshold,
    clopper_pearson_ci,
    clopper_pearson_upper,
    compute_confidence_signal_np,
    compute_confidence_signal_torch,
    evaluate_offline_policy,
    evaluate_signal_discriminative_power,
    stratified_calibration_eval_split,
)
from vision_bench.benchmarks.exp_f_adaptive import run_experiment_f
from vision_bench.config import AdaptivePrecisionConfig
from vision_bench.models.registry import IMAGENET_MEAN, IMAGENET_STD, LoadedModel, ModelSpec


class _TinyPrecisionNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(7)
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(8, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _tiny_loaded() -> LoadedModel:
    spec = ModelSpec(
        name="tiny_adapt",
        family="cnn",
        weights_name="unit_test",
        input_size=32,
        resize_size=32,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        num_classes=10,
    )
    m = _TinyPrecisionNet().eval()
    return LoadedModel(
        spec=spec,
        model=m,
        pretrained=False,
        weights_version="unit_test",
        num_parameters=sum(p.numel() for p in m.parameters()),
        categories=None,
        preprocess_pil=lambda img: torch.zeros(3, 32, 32),
    )


def test_confidence_signals_torch_numpy_parity_and_auroc() -> None:
    rng = np.random.default_rng(42)
    logits_np = rng.normal(0.0, 2.0, size=(32, 10)).astype(np.float32)
    logits_t = torch.from_numpy(logits_np)

    for sig in ("margin", "max_prob", "neg_entropy", "logit_gap"):
        s_np = compute_confidence_signal_np(logits_np, sig)
        s_t = compute_confidence_signal_torch(logits_t, sig).numpy()
        assert np.allclose(s_np, s_t, atol=1e-5)

    # Perfect separation => AUROC = 1.0
    scores = np.array([0.01, 0.02, 0.03, 0.50, 0.80, 0.90])
    flips = np.array([True, True, True, False, False, False])
    power = evaluate_signal_discriminative_power(scores, flips)
    assert power["auroc"] == 1.0
    assert power["average_precision"] == 1.0


def test_stratified_split_isolation_and_class_balance() -> None:
    labels = np.repeat(np.arange(10), 20)
    ids = [f"s_{i:03d}" for i in range(200)]
    split = stratified_calibration_eval_split(labels, ids, calibration_fraction=0.30, seed=42)

    assert len(split.cal_indices) == 60
    assert len(split.eval_indices) == 140
    assert set(split.cal_indices).isdisjoint(set(split.eval_indices))
    assert set(split.cal_indices) | set(split.eval_indices) == set(range(200))
    for cls_counts in split.per_class_counts.values():
        assert cls_counts["cal"] == 6
        assert cls_counts["eval"] == 14


def test_clopper_pearson_and_risk_aware_calibration_honesty() -> None:
    # At k=0, n=100, exact 95% upper bound is 1 - 0.05^(1/100) ≈ 0.02951
    up = clopper_pearson_upper(0, 100, alpha=0.05)
    assert pytest.approx(up, rel=1e-4) == 1.0 - (0.05 ** (1.0 / 100.0))
    lo, hi = clopper_pearson_ci(5, 100, alpha=0.05)
    assert 0.0 < lo < 0.05 < hi < 0.15

    # On n=100 calibration samples, 0 observed errors CANNOT certify epsilon=0.001 (0.1%)!
    scores = np.linspace(0.01, 0.99, 100)
    flips = scores < 0.06  # 5 flips at bottom
    cal_strict = calibrate_risk_aware_threshold(scores, flips, target_epsilon=0.001, signal="margin")
    assert cal_strict.empirical_constraint_satisfied is True
    assert cal_strict.cal_empirical_disagreement_count == 0
    assert cal_strict.cp95_feasible is False
    assert cal_strict.statistical_upper_bound_status == "statistically_unresolved"

    # At epsilon=0.05 on n=100, empirical constraint allows 5/100=5% (0% fallback, CP95=11.3%),
    # while CP95 certification IS feasible at a stricter threshold (<=1 residual flip -> CP95=4.66%)!
    cal_loose = calibrate_risk_aware_threshold(scores, flips, target_epsilon=0.05, signal="margin")
    assert cal_loose.empirical_constraint_satisfied is True
    assert cal_loose.cp95_feasible is True
    assert cal_loose.cp95_certified_threshold is not None
    assert cal_loose.statistical_upper_bound_status == "statistically_unresolved"

    # When 0 flips occur and epsilon=0.05 on n=100, CP95 upper bound (2.95%) <= 5% => certified_95!
    cal_zero = calibrate_risk_aware_threshold(
        scores, np.zeros(100, dtype=bool), target_epsilon=0.05, signal="margin"
    )
    assert cal_zero.statistical_upper_bound_status == "certified_95"
    assert cal_zero.cal_cp_upper95 <= 0.05


def test_adaptive_engine_zero_partial_full_fallback_ordering_and_fp32_weight_isolation() -> None:
    loaded = _tiny_loaded()
    torch.manual_seed(99)
    # 11 samples -> tests incomplete final batch [4, 4, 3]!
    x = torch.randn(11, 3, 32, 32)
    batches = [x[:4], x[4:8], x[8:]]

    engine = AdaptivePrecisionEngine(
        loaded_model=loaded,
        device=torch.device("cpu"),
        low_precision="bf16_cast",
        signal="margin",
        threshold=0.0,
        policy_mode="adaptive",
    )

    # Verify FP32 weights are strictly independent of cast BF16 weights (NEVER upcast BF16!)
    fp32_w = next(engine.fp32_model.parameters())
    bf16_w = next(engine.low_model.parameters())
    orig_w = next(loaded.model.parameters())
    assert fp32_w.dtype == torch.float32
    assert bf16_w.dtype == torch.bfloat16
    assert torch.equal(fp32_w, orig_w)
    # Confirm bf16 cast actually differs from fp32 so isolation is non-trivial
    assert not torch.equal(bf16_w.float(), fp32_w)

    # Reference pure FP32 & pure static BF16 logits
    engine.set_policy("fp32_only")
    tm_fp32, lg_fp32 = engine.run_batches_timed(batches, return_logits=True)
    engine.set_policy("static_low")
    tm_low, lg_low = engine.run_batches_timed(batches, return_logits=True)
    assert lg_fp32 is not None and lg_low is not None
    assert tm_fp32.last_batch_size == 3 and tm_low.last_batch_size == 3

    # Case 1: Zero fallback (threshold = -1.0 -> score never < -1.0)
    engine.set_policy("adaptive", "margin", -1.0)
    tm_zero, lg_zero = engine.run_batches_timed(batches, return_logits=True)
    assert tm_zero.total_fallback_samples == 0
    assert tm_zero.zero_fallback_batches == 3
    assert np.allclose(lg_zero, lg_low, atol=1e-6)

    # Case 2: Full fallback (threshold = 2.0 -> margin <= 1.0 always triggers fallback)
    engine.set_policy("adaptive", "margin", 2.0)
    tm_full, lg_full = engine.run_batches_timed(batches, return_logits=True)
    assert tm_full.total_fallback_samples == 11
    assert tm_full.full_fallback_batches == 3
    assert np.allclose(lg_full, lg_fp32, atol=1e-6)

    # Case 3: Partial fallback (threshold strictly between sorted margins to avoid float32/64 exact ties)
    low_margins = compute_confidence_signal_np(lg_low, "margin")
    sorted_m = np.sort(low_margins)
    mid_tau = float(0.5 * (sorted_m[4] + sorted_m[5]))
    engine.set_policy("adaptive", "margin", mid_tau)
    tm_part, lg_part = engine.run_batches_timed(batches, measure_breakdown=True, return_logits=True)
    assert 0 < tm_part.total_fallback_samples < 11
    expected_mask = low_margins < mid_tau
    expected_logits = np.where(expected_mask[:, None], lg_fp32, lg_low)
    assert np.allclose(lg_part, expected_logits, atol=1e-5)

    # Offline evaluation matches online outputs
    eval_m = evaluate_offline_policy(
        policy_name="test_partial",
        policy_family="Policy C",
        signal="margin",
        threshold=mid_tau,
        oracle_only=False,
        split_name="eval",
        fp32_logits=lg_fp32,
        low_logits=lg_low,
        fallback_mask=expected_mask,
    )
    assert eval_m.fallback_count == int(np.sum(expected_mask))


def test_experiment_f_end_to_end_cpu_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vision_bench.benchmarks.exp_f_adaptive as exp_f_mod

    monkeypatch.setattr(exp_f_mod, "load_model", lambda *args, **kwargs: _tiny_loaded())
    cfg = AdaptivePrecisionConfig(
        enabled=True,
        models=["tiny_adapt"],
        low_precisions=["bf16_cast"],
        dataset="synthetic",
        max_samples=30,
        calibration_fraction=0.30,
        eval_batch_size=8,
        margin_thresholds=[0.01, 0.10],
        risk_epsilons=[0.001, 0.05],
        alternative_signals=["margin", "max_prob", "neg_entropy", "logit_gap"],
        timing_batch_sizes=[1, 4],
        timing_warmup_trials=1,
        timing_trials=2,
        timing_max_samples=10,
    )
    res = run_experiment_f(
        cfg=cfg,
        device=torch.device("cpu"),
        data_dir=tmp_path / "data",
        seed=42,
        pretrained=False,
        cache_dir=tmp_path / "cache",
    )
    assert res["experiment"] == "exp_f_adaptive_precision"
    assert len(res["records"]) > 5
    assert len(res["online_systems_benchmark"]) > 0
    assert any(r.get("oracle_only") is True for r in res["records"])
    assert any(r.get("policy_family") == "Policy D: Calibrated Risk-Aware" for r in res["records"])


def test_experiment_f_unsupported_hardware_reports_cleanly_without_silent_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vision_bench.benchmarks.exp_f_adaptive as exp_f_mod

    monkeypatch.setattr(exp_f_mod, "load_model", lambda *args, **kwargs: _tiny_loaded())
    cfg = AdaptivePrecisionConfig(
        enabled=True,
        models=["tiny_adapt"],
        low_precisions=["fp16_amp"],
        dataset="synthetic",
        max_samples=20,
        calibration_fraction=0.30,
        eval_batch_size=8,
        timing_batch_sizes=[4],
        timing_warmup_trials=1,
        timing_trials=1,
        timing_max_samples=8,
    )
    res = run_experiment_f(
        cfg=cfg,
        device=torch.device("cpu"),
        data_dir=tmp_path / "data",
        seed=42,
        pretrained=False,
        cache_dir=tmp_path / "cache",
    )
    assert len(res["records"]) == 1
    assert res["records"][0]["status"] == "unsupported"
    assert res["online_systems_benchmark"] == []
