"""Experiment F: Confidence-Aware Adaptive Precision Inference (Calibration + Real Online Execution)."""

from __future__ import annotations

import gc
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from vision_bench.adaptive.calibration import (
    calibrate_risk_aware_threshold,
    evaluate_offline_policy,
    stratified_calibration_eval_split,
)
from vision_bench.adaptive.engine import AdaptivePrecisionEngine
from vision_bench.adaptive.signals import (
    compute_confidence_signal_np,
    evaluate_signal_discriminative_power,
)
from vision_bench.backends.pytorch_eager import PyTorchEagerBackend
from vision_bench.config import AdaptivePrecisionConfig
from vision_bench.datasets.imagenette import (
    ImagenetteDataset,
    ensure_imagenette,
    verify_imagenette_mapping,
)
from vision_bench.datasets.synthetic import generate_synthetic_batch
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.stats import paired_difference_ci, summarize_samples
from vision_bench.metrics.timing import (
    configure_tf32,
    cuda_sync,
    reset_peak_memory,
    set_deterministic_seed,
)
from vision_bench.models.registry import describe_model_metadata, load_model
from vision_bench.provenance import fingerprint_strings

logger = get_logger("benchmarks.exp_f")


def _collect_logits_from_tensor(
    backend: PyTorchEagerBackend,
    full_x_cpu: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Collect ordered float32 logits across all batches from pre-decoded CPU tensors."""
    outputs: list[np.ndarray] = []
    n = full_x_cpu.shape[0]
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            x_b = full_x_cpu[start : start + batch_size].to(device, non_blocking=False)
            out = backend.infer_device(x_b)
            outputs.append(out.detach().to(device="cpu", dtype=torch.float32).numpy())
    cuda_sync(device)
    return np.concatenate(outputs, axis=0)


def _select_stratified_timing_subset(
    eval_indices: list[int],
    labels: np.ndarray,
    max_samples: int,
    seed: int,
) -> list[int]:
    """Select a deterministic stratified subset of held-out evaluation indices for real GPU timing."""
    if max_samples <= 0 or len(eval_indices) <= max_samples:
        return list(eval_indices)

    rng = random.Random(seed + 101)
    by_cls: dict[int, list[int]] = {}
    for idx in eval_indices:
        by_cls.setdefault(int(labels[idx]), []).append(idx)

    classes = sorted(by_cls.keys())
    quota = max(1, max_samples // len(classes))
    rem = max(0, max_samples - quota * len(classes))
    chosen: list[int] = []
    for i, cls_id in enumerate(classes):
        items = list(by_cls[cls_id])
        rng.shuffle(items)
        take = min(len(items), quota + (1 if i < rem else 0))
        chosen.extend(items[:take])
    chosen = sorted(chosen)[:max_samples]
    return chosen


def _make_policy_record(
    *,
    model_name: str,
    model_family: str,
    model_meta: dict[str, Any],
    low_prec: str,
    device: torch.device,
    dataset: str,
    is_real: bool,
    fp32_eval: np.ndarray,
    low_eval: np.ndarray,
    eval_labels: np.ndarray | None,
    policy_name: str,
    policy_family: str,
    signal: str,
    threshold: float | None,
    oracle_only: bool,
    mask_eval: np.ndarray,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one offline policy on the held-out split and assemble a flat record."""
    m = evaluate_offline_policy(
        policy_name=policy_name,
        policy_family=policy_family,
        signal=signal,
        threshold=threshold,
        oracle_only=oracle_only,
        split_name="held_out_eval",
        fp32_logits=fp32_eval,
        low_logits=low_eval,
        fallback_mask=mask_eval,
        labels=eval_labels,
    )
    row: dict[str, Any] = {
        "experiment": "exp_f_adaptive_precision",
        "model": model_name,
        "model_family": model_family,
        "model_meta": model_meta,
        "low_precision": low_prec,
        "device": str(device),
        "dataset": dataset,
        "is_real_dataset": is_real,
        "status": "ok",
        **m.to_dict(),
    }
    if extra:
        row.update(extra)
    return row


def run_experiment_f(
    cfg: AdaptivePrecisionConfig,
    device: torch.device,
    data_dir: Path,
    seed: int = 42,
    pretrained: bool = True,
    randomize_order: bool = True,
    cache_dir: Path = Path("cache"),
) -> dict[str, Any]:
    """Run Experiment F: Calibration-only threshold selection, held-out audit, and real online timing."""
    set_deterministic_seed(seed)
    # Strict IEEE FP32 reference MUST disable TF32!
    ref_tf32_state = configure_tf32(False)
    rng = random.Random(seed)

    is_real = cfg.dataset.lower() == "imagenette"
    imagenette_root = ensure_imagenette(data_dir, download=True) if is_real else None

    all_policy_records: list[dict[str, Any]] = []
    calibration_records: list[dict[str, Any]] = []
    signal_power_records: list[dict[str, Any]] = []
    online_timing_records: list[dict[str, Any]] = []
    split_metadata_by_model: dict[str, Any] = {}
    dataset_fingerprints: list[str] = []

    for model_name in cfg.models:
        loaded = load_model(model_name, pretrained=pretrained, device="cpu")
        model_meta = describe_model_metadata(loaded)

        # Build ordered dataset & deterministic stratified 30/70 calibration/evaluation split
        if is_real and imagenette_root is not None:
            verify_imagenette_mapping(loaded.categories)
            ds = ImagenetteDataset(
                root=imagenette_root,
                transform=loaded.preprocess_pil,
                split="val",
                max_samples=cfg.max_samples,
                seed=seed,
            )
            sample_ids = [f"{s.wnid}/{s.path.name}" for s in ds.samples]
            labels_arr = np.array([s.imagenet1k_idx for s in ds.samples], dtype=np.int64)
            # Decode all images ONCE per model so FP32 and all low-precision modes see identical
            # preprocessed tensors without repeating CPU PIL decoding 5x.
            loader = DataLoader(ds, batch_size=cfg.eval_batch_size, shuffle=False, drop_last=False)
            full_x_cpu = torch.cat([x_b for x_b, _, _ in loader], dim=0)
            sample_one = full_x_cpu[:1]
        else:
            ds = None
            n_syn = max(20, cfg.max_samples)
            full_x_cpu = generate_synthetic_batch(
                n_syn, 3, loaded.spec.input_size, loaded.spec.input_size, seed=seed
            )
            sample_ids = [f"syn_{i:05d}" for i in range(n_syn)]
            labels_arr = np.array([i % 10 for i in range(n_syn)], dtype=np.int64)
            sample_one = full_x_cpu[:1]

        split = stratified_calibration_eval_split(
            labels=labels_arr,
            sample_ids=sample_ids,
            calibration_fraction=cfg.calibration_fraction,
            seed=seed,
        )
        split_metadata_by_model[model_name] = split.to_metadata_dict()
        dataset_fingerprints.append(f"{model_name}:{split.cal_fingerprint}:{split.eval_fingerprint}")

        cal_idx = np.asarray(split.cal_indices, dtype=np.int64)
        eval_idx = np.asarray(split.eval_indices, dtype=np.int64)
        eval_labels = labels_arr[eval_idx] if is_real else None

        # Step 1: Collect strict FP32 reference logits (TF32=False)
        configure_tf32(False)
        fp32_backend = PyTorchEagerBackend()
        fp32_backend.prepare(loaded, sample_one, device, "fp32", cache_dir)
        fp32_logits_all = _collect_logits_from_tensor(
            fp32_backend, full_x_cpu, cfg.eval_batch_size, device
        )
        fp32_backend.cleanup()
        logger.info("Exp F collected FP32 reference logits for model=%s (n=%d)", model_name, len(sample_ids))

        fp32_cal = fp32_logits_all[cal_idx]
        fp32_eval = fp32_logits_all[eval_idx]
        fp32_top1_cal = np.argmax(fp32_cal, axis=1)
        fp32_top1_eval = np.argmax(fp32_eval, axis=1)
        fp32_margin_eval = compute_confidence_signal_np(fp32_eval, "margin")

        # Prepare pre-staged held-out real tensors for online GPU timing (strictly from held-out eval split!)
        timing_indices = _select_stratified_timing_subset(
            split.eval_indices, labels_arr, cfg.timing_max_samples, seed=seed
        )
        timing_indices_b1 = _select_stratified_timing_subset(
            split.eval_indices, labels_arr, min(80, cfg.timing_max_samples), seed=seed
        )
        timing_tensors_cpu = full_x_cpu[timing_indices]
        timing_fp32_logits = fp32_logits_all[np.asarray(timing_indices, dtype=np.int64)]
        timing_tensors_b1_cpu = full_x_cpu[timing_indices_b1]
        timing_fp32_logits_b1 = fp32_logits_all[np.asarray(timing_indices_b1, dtype=np.int64)]

        for low_prec in cfg.low_precisions:
            probe = PyTorchEagerBackend()
            supported, reason = probe.check_support(device, low_prec)
            if not supported:
                logger.info("Exp F skipping model=%s low_prec=%s: %s", model_name, low_prec, reason)
                all_policy_records.append(
                    {
                        "experiment": "exp_f_adaptive_precision",
                        "model": model_name,
                        "low_precision": low_prec,
                        "status": "unsupported",
                        "reason": reason,
                    }
                )
                continue

            configure_tf32(False)
            probe.prepare(loaded, sample_one, device, low_prec, cache_dir)
            low_logits_all = _collect_logits_from_tensor(
                probe, full_x_cpu, cfg.eval_batch_size, device
            )
            probe.cleanup()

            low_cal = low_logits_all[cal_idx]
            low_eval = low_logits_all[eval_idx]
            cal_flips = np.argmax(low_cal, axis=1) != fp32_top1_cal
            eval_flips = np.argmax(low_eval, axis=1) != fp32_top1_eval

            # Compute all observable low-precision confidence signals (ZERO FP32 info!)
            cal_signals = {
                sig: compute_confidence_signal_np(low_cal, sig) for sig in cfg.alternative_signals
            }
            eval_signals = {
                sig: compute_confidence_signal_np(low_eval, sig) for sig in cfg.alternative_signals
            }

            # Evaluate discriminative power of each observable signal on cal & held-out eval
            for sig in cfg.alternative_signals:
                p_cal = evaluate_signal_discriminative_power(cal_signals[sig], cal_flips)
                p_eval = evaluate_signal_discriminative_power(eval_signals[sig], eval_flips)
                signal_power_records.append(
                    {
                        "model": model_name,
                        "low_precision": low_prec,
                        "signal": sig,
                        "oracle_only": False,
                        "cal": p_cal,
                        "eval": p_eval,
                    }
                )
            # Oracle-only FP32 margin discriminative power (explicitly tagged!)
            signal_power_records.append(
                {
                    "model": model_name,
                    "low_precision": low_prec,
                    "signal": "oracle_fp32_margin",
                    "oracle_only": True,
                    "cal": evaluate_signal_discriminative_power(
                        compute_confidence_signal_np(fp32_cal, "margin"), cal_flips
                    ),
                    "eval": evaluate_signal_discriminative_power(fp32_margin_eval, eval_flips),
                }
            )

            def _record_eval(
                *,
                policy_name: str,
                policy_family: str,
                signal: str,
                threshold: float | None,
                oracle_only: bool,
                mask_eval: np.ndarray,
                extra: dict[str, Any] | None = None,
                _model_name: str = model_name,
                _model_family: str = loaded.spec.family,
                _model_meta: dict[str, Any] = model_meta,
                _low_prec: str = low_prec,
                _fp32_eval: np.ndarray = fp32_eval,
                _low_eval: np.ndarray = low_eval,
                _eval_labels: np.ndarray | None = eval_labels,
            ) -> dict[str, Any]:
                row = _make_policy_record(
                    model_name=_model_name,
                    model_family=_model_family,
                    model_meta=_model_meta,
                    low_prec=_low_prec,
                    device=device,
                    dataset=cfg.dataset,
                    is_real=is_real,
                    fp32_eval=_fp32_eval,
                    low_eval=_low_eval,
                    eval_labels=_eval_labels,
                    policy_name=policy_name,
                    policy_family=policy_family,
                    signal=signal,
                    threshold=threshold,
                    oracle_only=oracle_only,
                    mask_eval=mask_eval,
                    extra=extra,
                )
                all_policy_records.append(row)
                return row

            # Policy A: FP32 Reference
            _record_eval(
                policy_name="policy_a_fp32_reference",
                policy_family="Policy A: FP32 Reference",
                signal="none",
                threshold=None,
                oracle_only=False,
                mask_eval=np.ones(len(eval_idx), dtype=bool),
            )

            # Policy B: Static Low Precision
            _record_eval(
                policy_name="policy_b_static_low",
                policy_family="Policy B: Static Low Precision",
                signal="none",
                threshold=None,
                oracle_only=False,
                mask_eval=np.zeros(len(eval_idx), dtype=bool),
            )

            # Policy C: Fixed Margin Fallback across requested threshold sweep
            for tau in cfg.margin_thresholds:
                _record_eval(
                    policy_name=f"policy_c_margin_{tau:g}",
                    policy_family="Policy C: Fixed Margin Fallback",
                    signal="margin",
                    threshold=float(tau),
                    oracle_only=False,
                    mask_eval=eval_signals["margin"] < tau,
                )

            # Policy D: Calibrated Risk-Aware Fallback (fit ONLY on 30% calibration split!)
            calibrated_margin_eps010_tau: float | None = None
            for eps in cfg.risk_epsilons:
                cal_res = calibrate_risk_aware_threshold(
                    cal_scores=cal_signals["margin"],
                    cal_is_flip=cal_flips,
                    target_epsilon=eps,
                    signal="margin",
                )
                calibration_records.append(
                    {
                        "model": model_name,
                        "low_precision": low_prec,
                        **cal_res.to_dict(),
                    }
                )
                if abs(eps - 0.001) < 1e-9:
                    calibrated_margin_eps010_tau = cal_res.selected_threshold

                _record_eval(
                    policy_name=f"policy_d_calibrated_eps_{eps * 100:.2f}pct",
                    policy_family="Policy D: Calibrated Risk-Aware",
                    signal="margin",
                    threshold=cal_res.selected_threshold,
                    oracle_only=False,
                    mask_eval=eval_signals["margin"] < cal_res.selected_threshold,
                    extra={
                        "target_epsilon": eps,
                        "cal_fallback_rate": cal_res.cal_fallback_rate,
                        "cal_empirical_disagreement_rate": cal_res.cal_empirical_disagreement_rate,
                        "cal_cp_upper95": cal_res.cal_cp_upper95,
                        "statistical_upper_bound_status": cal_res.statistical_upper_bound_status,
                    },
                )

            # Policy E: Alternative Observable Confidence Signals calibrated on 30% split
            calibrated_logit_gap_tau: float | None = None
            for sig in cfg.alternative_signals:
                if sig == "margin":
                    continue
                for eps in [0.0005, 0.001, 0.0025, 0.005]:
                    cal_alt = calibrate_risk_aware_threshold(
                        cal_scores=cal_signals[sig],
                        cal_is_flip=cal_flips,
                        target_epsilon=eps,
                        signal=sig,
                    )
                    calibration_records.append(
                        {
                            "model": model_name,
                            "low_precision": low_prec,
                            **cal_alt.to_dict(),
                        }
                    )
                    if sig == "logit_gap" and abs(eps - 0.001) < 1e-9:
                        calibrated_logit_gap_tau = cal_alt.selected_threshold

                    _record_eval(
                        policy_name=f"policy_e_{sig}_eps_{eps * 100:.2f}pct",
                        policy_family="Policy E: Alternative Signals",
                        signal=sig,
                        threshold=cal_alt.selected_threshold,
                        oracle_only=False,
                        mask_eval=eval_signals[sig] < cal_alt.selected_threshold,
                        extra={
                            "target_epsilon": eps,
                            "cal_fallback_rate": cal_alt.cal_fallback_rate,
                            "cal_empirical_disagreement_rate": cal_alt.cal_empirical_disagreement_rate,
                            "cal_cp_upper95": cal_alt.cal_cp_upper95,
                            "statistical_upper_bound_status": cal_alt.statistical_upper_bound_status,
                        },
                    )

            # Oracle-only hindsight analysis (strictly excluded from deployable ranking!)
            for o_tau in [0.01, 0.05, 0.10]:
                _record_eval(
                    policy_name=f"oracle_fp32_margin_{o_tau:g}",
                    policy_family="Oracle-Only (Non-Deployable Hindsight Upper Bound)",
                    signal="oracle_fp32_margin",
                    threshold=float(o_tau),
                    oracle_only=True,
                    mask_eval=fp32_margin_eval < o_tau,
                )

            # =====================================================================
            # Phase 4 & 5: REAL ONLINE EXECUTED ADAPTIVE SYSTEM BENCHMARK
            # Run real adaptive engine on held-out real tensors across batch sizes
            # with randomized interleaved trials (NO analytical latency fakeouts!)
            # =====================================================================
            # Benchmark primary AMP modes (and cast modes for comparison when configured)
            engine = AdaptivePrecisionEngine(
                loaded_model=loaded,
                device=device,
                low_precision=low_prec,
                signal="margin",
                threshold=0.10,
                policy_mode="adaptive",
            )

            cal_tau = calibrated_margin_eps010_tau if calibrated_margin_eps010_tau is not None else 0.05
            gap_tau = calibrated_logit_gap_tau if calibrated_logit_gap_tau is not None else 1.5

            online_policies: list[tuple[str, str, str, float | None]] = [
                ("fp32_only", "fp32_only", "none", None),
                ("static_low", "static_low", "none", None),
                ("adaptive_margin_0.02", "adaptive", "margin", 0.02),
                ("adaptive_margin_0.10", "adaptive", "margin", 0.10),
                ("adaptive_calibrated_eps0.10pct", "adaptive", "margin", cal_tau),
                ("adaptive_logit_gap_eps0.10pct", "adaptive", "logit_gap", gap_tau),
            ]

            for bs in cfg.timing_batch_sizes:
                # For B=1, use up to 80 stratified held-out images (80 * 10 trials = 800 per-batch samples)
                # to preserve ample P99 sample size while avoiding multi-hour B=1 kernel-launch loops.
                bs_tensors_cpu = timing_tensors_b1_cpu if bs == 1 else timing_tensors_cpu
                bs_fp32_logits = timing_fp32_logits_b1 if bs == 1 else timing_fp32_logits
                # Partition held-out real tensors into batches (preserving incomplete tail batch!)
                batches_dev = [
                    bs_tensors_cpu[s : s + bs].to(device)
                    for s in range(0, bs_tensors_cpu.shape[0], bs)
                ]
                cuda_sync(device)

                # Warmup all policies before timing
                for _, p_mode, p_sig, p_tau in online_policies:
                    engine.set_policy(p_mode, p_sig, p_tau if p_tau is not None else 0.0)
                    for _ in range(max(1, cfg.timing_warmup_trials)):
                        _, _ = engine.run_batches_timed(batches_dev, measure_breakdown=False)

                # 10 randomized interleaved independent timing trials (pure execution, no breakdown overhead!)
                trial_runs: dict[str, list[dict[str, Any]]] = {p[0]: [] for p in online_policies}
                online_logits_check: dict[str, np.ndarray] = {}

                for t_idx in range(cfg.timing_trials):
                    order = list(online_policies)
                    if randomize_order:
                        rng.shuffle(order)
                    for p_name, p_mode, p_sig, p_tau in order:
                        engine.set_policy(p_mode, p_sig, p_tau if p_tau is not None else 0.0)
                        reset_peak_memory(device)
                        want_logits = t_idx == 0
                        tm, lg = engine.run_batches_timed(
                            batches_dev,
                            measure_breakdown=False,
                            return_logits=want_logits,
                        )
                        if want_logits and lg is not None:
                            online_logits_check[p_name] = lg
                        trial_runs[p_name].append(
                            {
                                "trial_index": t_idx,
                                "total_ms": tm.total_ms,
                                "throughput_ips": tm.throughput_ips,
                                "per_batch_ms": tm.per_batch_latencies_ms,
                                "fallback_rate": tm.fallback_rate,
                                "total_fallback_samples": tm.total_fallback_samples,
                                "zero_fb_batches": tm.zero_fallback_batches,
                                "partial_fb_batches": tm.partial_fallback_batches,
                                "full_fb_batches": tm.full_fallback_batches,
                                "fallback_batch_sizes": tm.fallback_batch_sizes,
                                "peak_memory_mb": tm.peak_memory_mb,
                                "peak_reserved_mb": tm.peak_reserved_mb,
                            }
                        )

                # Separate 1-pass stage breakdown measurement (kept distinct from pure end-to-end timing!)
                breakdowns: dict[str, dict[str, float]] = {}
                for p_name, p_mode, p_sig, p_tau in online_policies:
                    engine.set_policy(p_mode, p_sig, p_tau if p_tau is not None else 0.0)
                    b_tm, _ = engine.run_batches_timed(batches_dev, measure_breakdown=True)
                    breakdowns[p_name] = {
                        "breakdown_total_ms": b_tm.total_ms,
                        "low_precision_ms": b_tm.low_precision_ms,
                        "confidence_ms": b_tm.confidence_ms,
                        "select_gather_ms": b_tm.select_gather_ms,
                        "fp32_fallback_ms": b_tm.fp32_fallback_ms,
                        "scatter_ms": b_tm.scatter_ms,
                    }

                fp32_trial_ms = [t["total_ms"] for t in trial_runs["fp32_only"]]
                low_trial_ms = [t["total_ms"] for t in trial_runs["static_low"]]
                fp32_mean_ms = float(np.mean(fp32_trial_ms))
                low_mean_ms = float(np.mean(low_trial_ms))

                for p_name, p_mode, p_sig, p_tau in online_policies:
                    runs = trial_runs[p_name]
                    tot_sum = summarize_samples([r["total_ms"] for r in runs], seed=seed)
                    ips_sum = summarize_samples([r["throughput_ips"] for r in runs], seed=seed)
                    pooled_batch_ms = [v for r in runs for v in r["per_batch_ms"]]
                    batch_sum = summarize_samples(pooled_batch_ms, seed=seed)

                    fb_rate = float(runs[0]["fallback_rate"])
                    # Theoretical linear cost strictly for comparison against REAL measured cost!
                    theoretical_linear_ms = (
                        fp32_mean_ms
                        if p_mode == "fp32_only"
                        else low_mean_ms + fb_rate * fp32_mean_ms
                    )
                    overhead_vs_linear_ms = tot_sum.mean - theoretical_linear_ms

                    # Verify real online output residual disagreement vs FP32 reference
                    on_lg = online_logits_check[p_name]
                    on_flips = int(
                        np.sum(np.argmax(on_lg, axis=1) != np.argmax(bs_fp32_logits, axis=1))
                    )
                    on_disagree_rate = on_flips / bs_fp32_logits.shape[0]

                    fb_sizes = runs[0]["fallback_batch_sizes"]
                    fb_size_summary = {
                        "count_nonempty": len(fb_sizes),
                        "mean": float(np.mean(fb_sizes)) if fb_sizes else 0.0,
                        "median": float(np.median(fb_sizes)) if fb_sizes else 0.0,
                        "max": int(max(fb_sizes)) if fb_sizes else 0,
                        "min": int(min(fb_sizes)) if fb_sizes else 0,
                    }

                    online_timing_records.append(
                        {
                            "model": model_name,
                            "low_precision": low_prec,
                            "policy_name": p_name,
                            "policy_mode": p_mode,
                            "signal": p_sig,
                            "threshold": p_tau,
                            "batch_size": bs,
                            "num_samples": int(bs_tensors_cpu.shape[0]),
                            "num_batches": len(batches_dev),
                            "last_batch_size": int(batches_dev[-1].shape[0]),
                            "num_trials": len(runs),
                            "total_ms_mean": tot_sum.mean,
                            "total_ms_median": tot_sum.median,
                            "total_ms_std": tot_sum.std,
                            "total_ms_ci95_low": tot_sum.ci95_low,
                            "total_ms_ci95_high": tot_sum.ci95_high,
                            "batch_latency_p50_ms": batch_sum.median,
                            "batch_latency_p95_ms": batch_sum.p95,
                            "batch_latency_p99_ms": batch_sum.p99,
                            "batch_latency_n": batch_sum.n_samples,
                            "batch_quantile_warning": batch_sum.quantile_warning,
                            "throughput_ips_mean": ips_sum.mean,
                            "throughput_ips_ci95_low": ips_sum.ci95_low,
                            "throughput_ips_ci95_high": ips_sum.ci95_high,
                            "speedup_vs_fp32": (fp32_mean_ms / tot_sum.mean) if tot_sum.mean > 0 else 1.0,
                            "slowdown_vs_static_low": (
                                (tot_sum.mean / low_mean_ms) if low_mean_ms > 0 else 1.0
                            ),
                            "theoretical_linear_cost_ms": theoretical_linear_ms,
                            "real_overhead_vs_linear_ms": overhead_vs_linear_ms,
                            "paired_diff_ms_vs_fp32": paired_difference_ci(
                                fp32_trial_ms, [r["total_ms"] for r in runs], seed=seed
                            ),
                            "paired_diff_ms_vs_static_low": paired_difference_ci(
                                low_trial_ms, [r["total_ms"] for r in runs], seed=seed
                            ),
                            "fallback_rate": fb_rate,
                            "fallback_samples": int(runs[0]["total_fallback_samples"]),
                            "zero_fallback_batches": int(runs[0]["zero_fb_batches"]),
                            "partial_fallback_batches": int(runs[0]["partial_fb_batches"]),
                            "full_fallback_batches": int(runs[0]["full_fb_batches"]),
                            "fallback_batch_size_summary": fb_size_summary,
                            "online_residual_flips": on_flips,
                            "online_residual_disagreement_rate": on_disagree_rate,
                            "peak_memory_mb": float(np.max([r["peak_memory_mb"] for r in runs])),
                            "peak_reserved_mb": float(np.max([r["peak_reserved_mb"] for r in runs])),
                            "model_copy_overhead_mb": engine.model_copy_overhead_mb,
                            "stage_breakdown_ms": breakdowns[p_name],
                            "raw_trial_total_ms": [r["total_ms"] for r in runs],
                        }
                    )

                del batches_dev
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            engine.cleanup()
            logger.info("Exp F completed model=%s low_precision=%s", model_name, low_prec)

        del loaded, full_x_cpu, fp32_logits_all, timing_tensors_cpu, timing_tensors_b1_cpu
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "experiment": "exp_f_adaptive_precision",
        "dataset": cfg.dataset,
        "is_real_dataset": is_real,
        "dataset_fingerprint": fingerprint_strings(dataset_fingerprints),
        "reference_precision": "fp32 (strict IEEE FP32, TF32=False)",
        "reference_tf32_state": ref_tf32_state,
        "data_reuse_disclosure": (
            "Experiment B previously evaluated the full Imagenette2-320 validation split (n=3,925) "
            "for exploratory margin analysis. Experiment F enforces a strict disjoint 30% calibration / "
            "70% held-out evaluation split for threshold fitting, while transparently noting prior "
            "dataset exploration."
        ),
        "splits": split_metadata_by_model,
        "signal_discriminative_power": signal_power_records,
        "calibration_audit": calibration_records,
        "online_systems_benchmark": online_timing_records,
        "records": all_policy_records,
    }
