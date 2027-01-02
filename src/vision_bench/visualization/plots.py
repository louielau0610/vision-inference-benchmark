"""Publication-grade benchmark plotting suite and Markdown report generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vision_bench.io_utils import write_text_canonical
from vision_bench.logging_utils import get_logger
from vision_bench.provenance import (
    IntegrityIssue,
    ProvenanceIntegrityError,
    ProvenanceValidationReport,
    load_suite_manifest,
    validate_suite_manifest,
)
from vision_bench.visualization.adaptive_plots import (
    plot_adaptive_risk_throughput_pareto,
    plot_adaptive_runtime_overhead,
    plot_fallback_vs_residual_disagreement,
    plot_policy_comparison_architectures,
    plot_region_workload_scaling,
    plot_threshold_vs_latency,
)
from vision_bench.visualization.architecture import generate_architecture_diagram
from vision_bench.visualization.stability_plots import (
    plot_adaptive_controlled_reeval,
    plot_fp32_baseline_contexts,
    plot_gpu_telemetry_timeline,
    plot_isolated_residency_ablation,
    plot_linux_docker_triton_compile,
    plot_order_and_cross_session,
    plot_timing_methodology_comparison,
)
from vision_bench.visualization.style import (
    PALETTE,
    SERIES_COLORS,
    SERIES_MARKERS,
    apply_publication_style,
    save_figure,
)

logger = get_logger("visualization.plots")

MODEL_LABELS = {
    "resnet50": "ResNet-50",
    "vit_b_16": "ViT-B/16",
    "mobilenet_v3_large": "MobileNetV3-L",
    "clip_vit_b_32": "CLIP ViT-B/32",
}

PRECISION_LABELS = {
    "fp32": "FP32 (No TF32)",
    "fp32_tf32": "FP32 (TF32)",
    "fp16_amp": "FP16 AMP",
    "bf16_amp": "BF16 AMP",
    "fp16_cast": "FP16 Cast",
    "bf16_cast": "BF16 Cast",
    "int8_dynamic": "INT8 Dynamic",
}

STRATEGY_LABELS = {
    "sequential": "Sequential (B=1)",
    "per_image": "Per-Image Batch",
    "cross_image": "Cross-Image Batch",
    "dynamic_microbatch": "Dynamic Micro-Batch",
}

BACKEND_LABELS = {
    "pytorch_eager": "PyTorch Eager",
    "onnxruntime": "ONNX Runtime",
    "torch_compile": "torch.compile",
    "tensorrt": "TensorRT",
}


def _lbl(mapping: dict[str, str], key: str) -> str:
    return mapping.get(key, key)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _compute_pareto_indices(latencies: np.ndarray, throughputs: np.ndarray) -> list[int]:
    """Find indices on the Pareto frontier (minimize latency, maximize throughput)."""
    order = np.argsort(latencies)
    frontier: list[int] = []
    best_tp = -1.0
    for idx in order:
        if throughputs[idx] > best_tp:
            frontier.append(int(idx))
            best_tp = float(throughputs[idx])
    return frontier


def plot_throughput_vs_batch_size(exp_a: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 1: Throughput (images/sec) vs Batch Size with bootstrap 95% CIs."""
    ok = [r for r in exp_a.get("records", []) if r.get("status") == "ok"]
    if len(ok) < 2:
        return []

    apply_publication_style()
    df = pd.DataFrame(ok)
    models = list(dict.fromkeys(df["model"].tolist()))
    fig, axes = plt.subplots(1, len(models), figsize=(5.8 * len(models), 4.3), squeeze=False)
    axes_flat = axes[0]

    sat = exp_a.get("saturation_analysis", {})

    for ax, model in zip(axes_flat, models, strict=True):
        sub_m = df[df["model"] == model]
        precisions = list(dict.fromkeys(sub_m["precision"].tolist()))
        for idx, prec in enumerate(precisions):
            sub = sub_m[sub_m["precision"] == prec].sort_values("batch_size")
            x = sub["batch_size"].to_numpy()
            y = sub["throughput_mean_ips"].to_numpy()
            color = SERIES_COLORS[idx % len(SERIES_COLORS)]
            marker = SERIES_MARKERS[idx % len(SERIES_MARKERS)]

            if sub["throughput_ci95_low"].notna().all():
                yerr_low = np.maximum(0.0, y - sub["throughput_ci95_low"].to_numpy())
                yerr_high = np.maximum(0.0, sub["throughput_ci95_high"].to_numpy() - y)
                ax.errorbar(
                    x,
                    y,
                    yerr=[yerr_low, yerr_high],
                    label=_lbl(PRECISION_LABELS, prec),
                    color=color,
                    marker=marker,
                    linewidth=2.0,
                )
            else:
                ax.plot(x, y, label=_lbl(PRECISION_LABELS, prec), color=color, marker=marker)

            # Mark saturation batch size
            sat_info = sat.get(f"{model}__{prec}", {})
            sat_bs = sat_info.get("saturation_batch_size")
            if sat_bs is not None and sat_bs in set(x.tolist()):
                sat_y = float(sub[sub["batch_size"] == sat_bs]["throughput_mean_ips"].iloc[0])
                ax.scatter([sat_bs], [sat_y], s=110, facecolors="none", edgecolors=color, linewidths=1.8, zorder=5)

        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(sub_m["batch_size"].unique()))
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Batch Size (log₂ scale)")
        ax.set_ylabel("Throughput (images / sec)")
        ax.set_title(f"{_lbl(MODEL_LABELS, model)}")
        ax.legend(loc="best")

    fig.suptitle(
        "Throughput vs. Batch Size (Error Bars: Bootstrap 95% CI; Rings: Saturation Onset)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "fig1_throughput_vs_batch_size")


def plot_latency_vs_batch_size(exp_a: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 2: Batch Latency and Amortized Per-Image Latency vs Batch Size."""
    ok = [r for r in exp_a.get("records", []) if r.get("status") == "ok"]
    if len(ok) < 2:
        return []

    apply_publication_style()
    df = pd.DataFrame(ok)
    models = list(dict.fromkeys(df["model"].tolist()))
    fig, axes = plt.subplots(2, len(models), figsize=(5.2 * len(models), 7.2), squeeze=False)

    for col, model in enumerate(models):
        sub_m = df[df["model"] == model]
        precisions = list(dict.fromkeys(sub_m["precision"].tolist()))
        ax_batch = axes[0, col]
        ax_amort = axes[1, col]

        for idx, prec in enumerate(precisions):
            sub = sub_m[sub_m["precision"] == prec].sort_values("batch_size")
            x = sub["batch_size"].to_numpy()
            y_lat = sub["latency_ms_mean"].to_numpy()
            y_amort = sub["amortized_ms_per_image"].to_numpy()
            color = SERIES_COLORS[idx % len(SERIES_COLORS)]
            marker = SERIES_MARKERS[idx % len(SERIES_MARKERS)]
            lbl = _lbl(PRECISION_LABELS, prec)

            if sub["latency_ms_ci95_low"].notna().all():
                el = np.maximum(0.0, y_lat - sub["latency_ms_ci95_low"].to_numpy())
                eh = np.maximum(0.0, sub["latency_ms_ci95_high"].to_numpy() - y_lat)
                ax_batch.errorbar(x, y_lat, yerr=[el, eh], label=lbl, color=color, marker=marker)
            else:
                ax_batch.plot(x, y_lat, label=lbl, color=color, marker=marker)
            ax_amort.plot(x, y_amort, label=lbl, color=color, marker=marker)

        all_bs = sorted(sub_m["batch_size"].unique())
        for ax in (ax_batch, ax_amort):
            ax.set_xscale("log", base=2)
            ax.set_xticks(all_bs)
            ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
            ax.set_ylim(bottom=0)

        ax_batch.set_title(f"{_lbl(MODEL_LABELS, model)} — Batch Latency")
        ax_amort.set_title(f"{_lbl(MODEL_LABELS, model)} — Amortized Latency")
        ax_amort.set_xlabel("Batch Size (log₂ scale)")
        if col == 0:
            ax_batch.set_ylabel("Batch Latency (ms)")
            ax_amort.set_ylabel("Amortized Latency (ms / image)")
        ax_batch.legend(loc="upper left", fontsize=8.3)
        ax_amort.legend(loc="upper right", fontsize=8.3)

    fig.suptitle(
        "Batch Latency vs. Amortized Per-Image Cost (Error Bars: Bootstrap 95% CI)",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "fig2_latency_vs_batch_size")


def plot_memory_vs_batch_size(exp_a: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 3: Peak GPU (or Process RSS) Memory vs Batch Size."""
    records = exp_a.get("records", [])
    ok = [r for r in records if r.get("status") == "ok"]
    oom = [r for r in records if r.get("status") == "oom"]
    if len(ok) < 2:
        return []

    apply_publication_style()
    df = pd.DataFrame(ok)
    is_cuda = any("cuda" in str(d) for d in df["device"])
    models = list(dict.fromkeys(df["model"].tolist()))
    fig, axes = plt.subplots(1, len(models), figsize=(5.3 * len(models), 4.3), squeeze=False)

    for col, (ax, model) in enumerate(zip(axes[0], models, strict=True)):
        sub_m = df[df["model"] == model]
        precisions = list(dict.fromkeys(sub_m["precision"].tolist()))
        for idx, prec in enumerate(precisions):
            sub = sub_m[sub_m["precision"] == prec].sort_values("batch_size")
            color = SERIES_COLORS[idx % len(SERIES_COLORS)]
            marker = SERIES_MARKERS[idx % len(SERIES_MARKERS)]
            ax.plot(
                sub["batch_size"],
                sub["peak_memory_mb"],
                label=_lbl(PRECISION_LABELS, prec),
                color=color,
                marker=marker,
            )

        m_oom = [r for r in oom if r["model"] == model]
        if m_oom:
            oom_bs = sorted({r["batch_size"] for r in m_oom})
            ax.axvline(
                min(oom_bs),
                color="#B91C1C",
                linestyle="--",
                linewidth=1.5,
                label=f"OOM onset (B={min(oom_bs)})",
            )

        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(sub_m["batch_size"].unique()))
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Batch Size (log₂ scale)")
        if col == 0:
            ax.set_ylabel("Peak Allocated GPU Memory (MiB)" if is_cuda else "Peak Process RSS (MiB)")
        ax.set_title(f"{_lbl(MODEL_LABELS, model)}")
        ax.legend(loc="upper left", fontsize=8.4)

    fig.suptitle("Peak Memory Footprint vs. Batch Size", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_figure(fig, out_dir / "fig3_memory_vs_batch_size")


def plot_precision_vs_agreement(exp_b: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 4: Precision vs Top-1 Flip Rate (1 - Agreement) and Mean Logit MAE."""
    ok = [r for r in exp_b.get("records", []) if r.get("status") == "ok"]
    if len(ok) < 2:
        return []

    apply_publication_style()
    rows = []
    for r in ok:
        if r["precision"] == "fp32":
            continue
        rel = r["reliability"]
        rows.append(
            {
                "model": r["model"],
                "precision": r["precision"],
                "flip_rate_pct": rel["top1_flip_rate"] * 100.0,
                "flip_ci_low_pct": rel["top1_flip_rate_ci95_low"] * 100.0,
                "flip_ci_high_pct": rel["top1_flip_rate_ci95_high"] * 100.0,
                "logit_mae": rel["logit_mae"],
                "kl_div": rel["kl_divergence_mean"],
            }
        )
    if not rows:
        return []
    df = pd.DataFrame(rows)
    models = list(dict.fromkeys(df["model"].tolist()))
    precs = list(dict.fromkeys(df["precision"].tolist()))

    fig, (ax_flip, ax_err) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    x = np.arange(len(precs))
    width = 0.74 / max(1, len(models))
    ymax_flip = max(float(df["flip_ci_high_pct"].max()) * 1.25, 0.5)

    for m_idx, model in enumerate(models):
        sub = df[df["model"] == model].set_index("precision")
        vals_flip = np.array(
            [sub.loc[p, "flip_rate_pct"] if p in sub.index else np.nan for p in precs], dtype=float
        )
        err_l = np.array(
            [
                max(0.0, sub.loc[p, "flip_rate_pct"] - sub.loc[p, "flip_ci_low_pct"])
                if p in sub.index
                else 0.0
                for p in precs
            ],
            dtype=float,
        )
        err_h = np.array(
            [
                max(0.0, sub.loc[p, "flip_ci_high_pct"] - sub.loc[p, "flip_rate_pct"])
                if p in sub.index
                else 0.0
                for p in precs
            ],
            dtype=float,
        )
        vals_mae = [sub.loc[p, "logit_mae"] if p in sub.index else np.nan for p in precs]
        offset = (m_idx - (len(models) - 1) / 2) * width
        color = SERIES_COLORS[m_idx % len(SERIES_COLORS)]

        bars1 = ax_flip.bar(
            x + offset,
            vals_flip,
            yerr=[err_l, err_h],
            capsize=2.5,
            width=width * 0.88,
            label=_lbl(MODEL_LABELS, model),
            color=color,
            edgecolor="#1F2937",
            linewidth=0.6,
            error_kw={"elinewidth": 1.0, "ecolor": "#374151"},
        )
        for bar, val, eh in zip(bars1, vals_flip, err_h, strict=True):
            if np.isfinite(val) and val >= 0.05:
                ax_flip.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + eh + ymax_flip * 0.02,
                    f"{val:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                )

        ax_err.bar(
            x + offset,
            vals_mae,
            width=width * 0.88,
            label=_lbl(MODEL_LABELS, model),
            color=color,
            edgecolor="#1F2937",
            linewidth=0.6,
        )

    tick_labels = [_lbl(PRECISION_LABELS, p) for p in precs]
    ax_flip.set_xticks(x)
    ax_flip.set_xticklabels(tick_labels, rotation=18, ha="right")
    ax_flip.set_ylim(0, ymax_flip)
    ax_flip.set_ylabel("Top-1 Flip Rate vs. Strict FP32 (%)")
    ax_flip.set_title("Top-1 Flip Rate (Agreement = 100% − Flip Rate; Wilson 95% CI)")
    ax_flip.legend(loc="upper left")

    ax_err.set_xticks(x)
    ax_err.set_xticklabels(tick_labels, rotation=18, ha="right")
    ax_err.set_ylim(bottom=0)
    ax_err.set_ylabel("Mean Absolute Logit Error (MAE)")
    ax_err.set_title("Mean Absolute Logit Deviation vs. Strict FP32")
    ax_err.legend(loc="upper left")

    n_samples = ok[0].get("num_samples", "?")
    ds_name = ok[0].get("dataset", "dataset")
    fig.suptitle(
        f"Numerical Precision vs. Prediction Reliability ({ds_name}, n={n_samples} paired samples)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "fig4_precision_vs_agreement")


def plot_backend_speedup(exp_d: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 5: Backend Speedup vs PyTorch Eager across precisions and batch sizes."""
    ok = [r for r in exp_d.get("records", []) if r.get("status") == "ok"]
    if len(ok) < 2:
        return []

    apply_publication_style()
    df = pd.DataFrame(ok)
    precs = list(dict.fromkeys(df["precision"].tolist()))
    multi_precs = [p for p in precs if df[df["precision"] == p]["backend"].nunique() >= 2]
    if not multi_precs:
        multi_precs = precs[:1]

    models = list(dict.fromkeys(df["model"].tolist()))
    all_backends = list(dict.fromkeys(df["backend"].tolist()))
    fig, axes = plt.subplots(
        len(multi_precs),
        len(models),
        figsize=(5.3 * len(models), 4.0 * len(multi_precs) + 0.5),
        squeeze=False,
    )

    legend_handles = None
    legend_labels = None

    for row_idx, prec in enumerate(multi_precs):
        sub_p = df[df["precision"] == prec]
        batch_sizes = sorted(sub_p["batch_size"].unique())

        for col_idx, model in enumerate(models):
            ax = axes[row_idx, col_idx]
            sub_m = sub_p[sub_p["model"] == model]
            x = np.arange(len(batch_sizes))
            width = 0.72 / max(1, len(all_backends))

            ymax = 1.35
            for b_idx, b_name in enumerate(all_backends):
                sub_b = sub_m[sub_m["backend"] == b_name].set_index("batch_size")
                vals = [
                    sub_b.loc[bs, "speedup_vs_eager"] if bs in sub_b.index else np.nan
                    for bs in batch_sizes
                ]
                finite_vals = [v for v in vals if np.isfinite(v)]
                if finite_vals:
                    ymax = max(ymax, max(finite_vals) * 1.24)
                offset = (b_idx - (len(all_backends) - 1) / 2) * width
                bars = ax.bar(
                    x + offset,
                    [v if np.isfinite(v) else 0.0 for v in vals],
                    width=width * 0.90,
                    label=_lbl(BACKEND_LABELS, b_name),
                    color=SERIES_COLORS[b_idx % len(SERIES_COLORS)],
                    edgecolor="#1F2937",
                    linewidth=0.6,
                )
                for bar, v in zip(bars, vals, strict=True):
                    if np.isfinite(v):
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            v + ymax * 0.025,
                            f"{v:.2f}×",
                            ha="center",
                            va="bottom",
                            fontsize=8.0,
                        )
                    else:
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            ymax * 0.03,
                            "N/A",
                            ha="center",
                            va="bottom",
                            fontsize=7.2,
                            color="#6B7280",
                            style="italic",
                        )

            if legend_handles is None:
                legend_handles, legend_labels = ax.get_legend_handles_labels()

            ax.axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0)
            ax.set_xticks(x)
            ax.set_xticklabels([f"B={bs}" for bs in batch_sizes])
            ax.set_ylim(0, ymax)
            if col_idx == 0:
                ax.set_ylabel("Speedup vs. PyTorch Eager (×)")
            ax.set_title(f"{_lbl(MODEL_LABELS, model)} · {_lbl(PRECISION_LABELS, prec)}")

    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.965),
            ncol=len(all_backends),
            frameon=True,
        )
    fig.suptitle(
        "Inference Backend Speedup Comparison (Steady-State Throughput; N/A = Unsupported Op)",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    return save_figure(fig, out_dir / "fig5_backend_speedup")


def plot_region_batching(exp_c: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 6: Region-Level Batching Throughput & Preprocess/Forward Breakdown."""
    ok = [r for r in exp_c.get("records", []) if r.get("status") == "ok"]
    if len(ok) < 2:
        return []

    apply_publication_style()
    df = pd.DataFrame(ok)
    models = list(dict.fromkeys(df["model"].tolist()))

    fig, axes = plt.subplots(1, len(models), figsize=(6.0 * len(models), 4.5), squeeze=False)
    for ax, model in zip(axes[0], models, strict=True):
        sub_m = df[df["model"] == model]
        strategies = list(dict.fromkeys(sub_m["strategy"].tolist()))
        for idx, strat in enumerate(strategies):
            sub = sub_m[sub_m["strategy"] == strat].sort_values("regions_per_image")
            x = sub["regions_per_image"].to_numpy()
            y = sub["regions_per_sec_mean"].to_numpy()
            color = SERIES_COLORS[idx % len(SERIES_COLORS)]
            marker = SERIES_MARKERS[idx % len(SERIES_MARKERS)]

            if sub["regions_per_sec_ci95_low"].notna().all():
                yerr_l = np.maximum(0.0, y - sub["regions_per_sec_ci95_low"].to_numpy())
                yerr_h = np.maximum(0.0, sub["regions_per_sec_ci95_high"].to_numpy() - y)
                ax.errorbar(
                    x,
                    y,
                    yerr=[yerr_l, yerr_h],
                    label=_lbl(STRATEGY_LABELS, strat),
                    color=color,
                    marker=marker,
                )
            else:
                ax.plot(x, y, label=_lbl(STRATEGY_LABELS, strat), color=color, marker=marker)

        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(sub_m["regions_per_image"].unique()))
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Regions per Image (log₂ scale)")
        ax.set_ylabel("End-to-End Throughput (regions / sec)")
        ax.set_title(f"{_lbl(MODEL_LABELS, model)} ({sub_m['num_images'].iloc[0]} images)")
        ax.legend(loc="best")

    fig.suptitle("Region-Level Batched Inference Throughput Across Strategies", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_figure(fig, out_dir / "fig6_region_batching")


def plot_flip_rate_vs_margin(exp_b: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 7: Prediction Flip Rate vs FP32 Top-1/Top-2 Confidence Margin."""
    ok = [
        r
        for r in exp_b.get("records", [])
        if r.get("status") == "ok" and r.get("precision") != "fp32"
    ]
    if not ok:
        return []

    apply_publication_style()
    models = list(dict.fromkeys(r["model"] for r in ok))
    fig, axes = plt.subplots(1, len(models), figsize=(5.8 * len(models), 4.9), squeeze=False)
    legend_handles = None
    legend_labels = None

    for col_idx, (ax, model) in enumerate(zip(axes[0], models, strict=True)):
        m_recs = [r for r in ok if r["model"] == model]
        bin_labels = [b["bin_label"] for b in m_recs[0]["reliability"]["confidence_bins"]]
        bin_counts = [b["count"] for b in m_recs[0]["reliability"]["confidence_bins"]]
        x = np.arange(len(bin_labels))

        for idx, rec in enumerate(m_recs):
            bins = rec["reliability"]["confidence_bins"]
            rates = np.array([b["flip_rate"] * 100.0 for b in bins], dtype=np.float64)
            ci_l = np.array([b["flip_rate_ci95_low"] * 100.0 for b in bins], dtype=np.float64)
            ci_h = np.array([b["flip_rate_ci95_high"] * 100.0 for b in bins], dtype=np.float64)
            valid = np.array([b["count"] > 0 for b in bins], dtype=bool)
            if not np.any(valid):
                continue

            jitter = (idx - (len(m_recs) - 1) / 2.0) * 0.09
            color = SERIES_COLORS[idx % len(SERIES_COLORS)]
            marker = SERIES_MARKERS[idx % len(SERIES_MARKERS)]
            ax.errorbar(
                x[valid] + jitter,
                rates[valid],
                yerr=[
                    np.maximum(0.0, rates[valid] - ci_l[valid]),
                    np.maximum(0.0, ci_h[valid] - rates[valid]),
                ],
                label=_lbl(PRECISION_LABELS, rec["precision"]),
                color=color,
                marker=marker,
                linewidth=1.8,
            )

        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{lbl}\n(n={cnt})" for lbl, cnt in zip(bin_labels, bin_counts, strict=True)],
            fontsize=8.2,
        )
        ax.set_ylim(bottom=0)
        ax.set_xlabel("FP32 Confidence Margin (P_top1 − P_top2)")
        if col_idx == 0:
            ax.set_ylabel("Top-1 Prediction Flip Rate (%)")
        ax.set_title(f"{_lbl(MODEL_LABELS, model)}")

    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=len(legend_labels),
            frameon=True,
        )
    fig.suptitle(
        "Prediction Flip Rate vs. FP32 Confidence Margin (Error Bars: Wilson 95% CI)",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    return save_figure(fig, out_dir / "fig7_flip_rate_vs_margin")


def plot_pareto_frontier(exp_a: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 8: Throughput–Latency Pareto Frontier across batch sizes and precisions."""
    ok = [r for r in exp_a.get("records", []) if r.get("status") == "ok"]
    if len(ok) < 2:
        return []

    apply_publication_style()
    df = pd.DataFrame(ok)
    models = list(dict.fromkeys(df["model"].tolist()))

    fig, axes = plt.subplots(1, len(models), figsize=(5.8 * len(models), 4.6), squeeze=False)
    for col_idx, (ax, model) in enumerate(zip(axes[0], models, strict=True)):
        sub_m = df[df["model"] == model].reset_index(drop=True)
        precisions = list(dict.fromkeys(sub_m["precision"].tolist()))

        lats = sub_m["latency_ms_mean"].to_numpy(dtype=np.float64)
        tps = sub_m["throughput_mean_ips"].to_numpy(dtype=np.float64)
        p_idx = _compute_pareto_indices(lats, tps)
        pareto_set = set(p_idx)

        for idx, prec in enumerate(precisions):
            sub = sub_m[sub_m["precision"] == prec].sort_values("batch_size")
            color = SERIES_COLORS[idx % len(SERIES_COLORS)]
            marker = SERIES_MARKERS[idx % len(SERIES_MARKERS)]
            ax.scatter(
                sub["latency_ms_mean"],
                sub["throughput_mean_ips"],
                label=_lbl(PRECISION_LABELS, prec),
                color=color,
                marker=marker,
                s=52,
                alpha=0.88,
                zorder=3,
            )

        ax.plot(
            lats[p_idx],
            tps[p_idx],
            color="#111827",
            linestyle="--",
            linewidth=1.6,
            label="Pareto Frontier",
            zorder=4,
        )

        # Annotate Pareto-optimal operating points cleanly without overlapping collisions
        for i in p_idx:
            bs = int(sub_m.loc[i, "batch_size"])
            if bs in {1, 4, 8, 16, 32, 64, 128}:
                ax.annotate(
                    f"B={bs}",
                    (lats[i], tps[i]),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=7.8,
                    color="#111827",
                    fontweight="bold",
                )

        # Also annotate largest FP32 dominated point to show latency/throughput trade-off clearly
        fp32_max = sub_m[sub_m["precision"] == "fp32"].sort_values("batch_size").tail(1)
        if not fp32_max.empty and int(fp32_max.index[0]) not in pareto_set:
            row = fp32_max.iloc[0]
            ax.annotate(
                f"FP32 B={int(row['batch_size'])}",
                (row["latency_ms_mean"], row["throughput_mean_ips"]),
                textcoords="offset points",
                xytext=(-44, 7),
                fontsize=7.6,
                color=SERIES_COLORS[0],
            )

        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Mean Batch Latency (ms)  ← Lower is Better")
        if col_idx == 0:
            ax.set_ylabel("Throughput (images / sec)  ↑ Higher is Better")
        ax.set_title(f"{_lbl(MODEL_LABELS, model)}")
        ax.legend(loc="lower right", fontsize=8.4)

    fig.suptitle("Throughput–Latency Pareto Frontier", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_figure(fig, out_dir / "fig8_pareto_frontier")


def plot_profiling_ab(exp_e: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 9: 2x2 Profiling Bottleneck Breakdown & Controlled Ablation."""
    ab = exp_e.get("multitrial_benchmark_ablation") or exp_e.get("ab_comparison", [])
    if len(ab) < 2:
        return []

    apply_publication_style()
    label_map = {
        "pil_nchw": "A: PIL CPU\n+ NCHW",
        "pil_channels_last": "A2: PIL CPU\n+ NHWC",
        "gpu_nchw": "B: GPU Tensor\n+ NCHW",
        "gpu_channels_last": "C: GPU Tensor\n+ NHWC",
        "baseline_pil_cpu": "Baseline\n(PIL CPU + NCHW)",
        "opt_tensor_preprocess": "Opt 1\n(GPU Crop + Pinned)",
        "opt_tensor_preprocess_channels_last": "Opt 2\n(GPU Crop + NHWC)",
    }
    labels = [label_map.get(v["variant"], v["variant"]) for v in ab]
    pre_ms = np.array([v["preprocess_ms_mean"] for v in ab], dtype=np.float64)
    inf_ms = np.array([v["inference_ms_mean"] for v in ab], dtype=np.float64)
    other_ms = np.array(
        [
            v.get(
                "remaining_overhead_ms_mean",
                max(0.0, v["total_ms_mean"] - v["preprocess_ms_mean"] - v["inference_ms_mean"]),
            )
            for v in ab
        ],
        dtype=np.float64,
    )
    totals = np.array([v["total_ms_mean"] for v in ab], dtype=np.float64)
    speedups = [v["speedup_vs_baseline"] for v in ab]

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(len(ab))
    w = 0.52

    ax.bar(
        x,
        pre_ms,
        width=w,
        label="Preprocess & H2D Transfer",
        color=PALETTE["orange"],
        edgecolor="#1F2937",
        linewidth=0.6,
    )
    ax.bar(
        x,
        inf_ms,
        width=w,
        bottom=pre_ms,
        label="Model Forward Pass",
        color=PALETTE["blue"],
        edgecolor="#1F2937",
        linewidth=0.6,
    )
    if np.any(other_ms > 0.05):
        ax.bar(
            x,
            other_ms,
            width=w,
            bottom=pre_ms + inf_ms,
            label="Remaining Pipeline Overhead",
            color=PALETTE["gray"],
            edgecolor="#1F2937",
            linewidth=0.6,
        )

    for i, (tot, sp) in enumerate(zip(totals, speedups, strict=True)):
        tag = f"{tot:.1f} ms\n({sp:.2f}×)" if i > 0 else f"{tot:.1f} ms\n(1.00×)"
        ax.text(
            i,
            tot + max(totals) * 0.02,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(totals) * 1.24)
    ax.set_ylabel("Multi-Trial Mean End-to-End Latency (ms)")
    wk = exp_e.get("workload", {})
    n_trials = ab[0].get("num_trials", "?")
    ax.set_title(
        f"2×2 Controlled Ablation: {_lbl(MODEL_LABELS, exp_e.get('model', ''))} "
        f"({wk.get('total_regions', '?')} regions, {exp_e.get('precision', '')}, K={n_trials} trials)"
    )
    ax.legend(loc="upper right")
    fig.tight_layout()
    return save_figure(fig, out_dir / "fig9_profiling_ab")


def _write_markdown_report(
    input_dir: Path,
    figures: list[Path],
    env: dict[str, Any] | None,
    exp_a: dict[str, Any] | None,
    exp_b: dict[str, Any] | None,
    exp_c: dict[str, Any] | None,
    exp_d: dict[str, Any] | None,
    exp_e: dict[str, Any] | None,
    provenance_audit: ProvenanceValidationReport | None = None,
    exp_f: dict[str, Any] | None = None,
    exp_f2: dict[str, Any] | None = None,
    exp_g: dict[str, Any] | None = None,
    exp_g6: dict[str, Any] | None = None,
    exp_h: dict[str, Any] | None = None,
    unverified_diagnostic: bool = False,
    figures_dir: Path | None = None,
    primary_manifest_exps: dict[str, Any] | None = None,
    historical_provenance: dict[str, Any] | None = None,
) -> Path:
    """Generate a traceable Markdown summary report from raw JSON results."""
    lines = ["# Vision Inference Benchmark — Automated Experimental Report", ""]

    if unverified_diagnostic:
        diag_note = [
            "> [!CAUTION]",
            "> **UNVERIFIED DIAGNOSTIC REPORT — ARTIFACT INTEGRITY CHECKS FAILED.**",
            "> Generated via explicit `--allow-unverified` override. Results below have NOT passed",
            "> SHA-256 / manifest provenance verification and must NOT be cited as verified benchmark outputs.",
        ]
        if figures_dir is not None:
            diag_note.append(
                f"> Diagnostic figures were isolated in `{figures_dir.as_posix()}` to avoid overwriting formal figures."
            )
        diag_note.append("")
        lines.extend(diag_note)

    if provenance_audit is not None:
        lines.extend(["## Provenance & Reproducibility Audit", ""])
        lines.append(
            f"- **Suite Manifest Present**: {provenance_audit.has_suite_manifest} | "
            f"**Integrity Valid**: {provenance_audit.is_valid} | "
            f"**Artifacts Verified**: {provenance_audit.artifacts_verified}/{provenance_audit.artifacts_checked}"
        )
        if provenance_audit.experiment_summaries:
            lines.append("")
            lines.append("| Experiment | Run ID | Origin | Device | Seed | Git Commit | Dirty | Primary Artifact SHA-256 | Timestamp (UTC) |")
            lines.append("|---|---|---|---|---:|---|---|---|---|")
            for ename, s in sorted(provenance_audit.experiment_summaries.items()):
                commit_disp = str(s.get("git_commit") or "unknown")[:12]
                prim_sha = "—"
                if primary_manifest_exps and isinstance(primary_manifest_exps.get(ename), dict):
                    entry = primary_manifest_exps[ename]
                    prim_rel = entry.get("primary_artifact")
                    for art in entry.get("artifacts", []):
                        if isinstance(art, dict) and art.get("relative_path") == prim_rel and art.get("sha256"):
                            prim_sha = f"`{str(art['sha256'])[:16]}...`"
                            break
                lines.append(
                    f"| {ename} | `{s.get('run_id')}` | {s.get('provenance_origin')} | "
                    f"{s.get('device')} | {s.get('seed')} | `{commit_disp}` | "
                    f"{s.get('git_dirty')} | {prim_sha} | {s.get('timestamp_utc')} |"
                )
        if historical_provenance is not None:
            lines.extend(["", "### External Historical Reference Provenance", ""])
            h_status = historical_provenance.get("status", "not_provided")
            lines.append(f"- **Historical Reference Status**: `{h_status}`")
            if historical_provenance.get("source_dir"):
                lines.append(f"- **Historical Source Directory**: `{historical_provenance['source_dir']}`")
            if h_status == "verified":
                lines.append(
                    f"- **Historical Integrity Valid**: {historical_provenance.get('integrity_valid')} | "
                    f"**Artifacts Verified**: {historical_provenance.get('artifacts_verified')}/{historical_provenance.get('artifacts_checked')}"
                )
                lines.append(
                    f"- **Referenced Experiment F Run ID**: `{historical_provenance.get('run_id')}` | "
                    f"**Artifact**: `{historical_provenance.get('primary_artifact')}` | "
                    f"**SHA-256**: `{historical_provenance.get('sha256')}`"
                )
            elif historical_provenance.get("note"):
                lines.append(f"- **Note**: {historical_provenance['note']}")
            for hw in historical_provenance.get("warnings", []):
                lines.append(f"- **Historical Warning**: {hw}")
            for he in historical_provenance.get("errors", []):
                lines.append(f"- **Historical Error (omitted from plots)**: {he}")
        if provenance_audit.warnings:
            lines.append("")
            lines.append("### Provenance Warnings")
            for w in provenance_audit.warnings:
                lines.append(f"- {w}")
        if provenance_audit.errors:
            lines.append("")
            lines.append("### Provenance Integrity Errors")
            for e in provenance_audit.errors:
                lines.append(f"- **ERROR**: {e}")
        lines.append("")

    if env:
        lines.extend(
            [
                "## Hardware & Software Environment",
                "",
                f"- **OS**: {env.get('os_platform')}",
                f"- **CPU**: {env.get('cpu_model')} ({env.get('cpu_physical_cores')} physical / {env.get('cpu_logical_cores')} logical cores)",
                f"- **Python / PyTorch / torchvision**: {env.get('python_version')} / {env.get('pytorch_version')} / {env.get('torchvision_version')}",
                f"- **CUDA Available**: {env.get('cuda_available')} (CUDA {env.get('cuda_runtime_version')}, Driver {env.get('nvidia_driver_version')})",
            ]
        )
        for gpu in env.get("gpus", []):
            lines.append(
                f"- **GPU[{gpu['index']}]**: {gpu['name']} ({gpu['total_memory_mb']:.0f} MiB, SM {gpu['compute_capability']}, BF16={gpu['bf16_supported']})"
            )
        lines.append(f"- **ONNX Runtime**: {env.get('onnxruntime_version')} (Providers: {env.get('onnxruntime_providers')})")
        lines.append(f"- **TensorRT**: {env.get('tensorrt_version') or 'Not installed'}")
        lines.append("")

    if exp_a:
        lines.extend(["## Experiment A — Batch Size Scaling", ""])
        lines.append("| Model | Precision | Batch | Mean Latency (ms) | P95 (ms) | Amortized (ms/img) | Throughput (img/s) | Speedup vs B=1 | Peak Mem (MiB) | Status |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in exp_a.get("records", []):
            if r.get("status") != "ok":
                lines.append(
                    f"| {r['model']} | {r['precision']} | {r['batch_size']} | — | — | — | — | — | — | {r['status']} |"
                )
                continue
            sp = f"{r['speedup_vs_b1']:.2f}×" if r.get("speedup_vs_b1") else "—"
            lines.append(
                f"| {r['model']} | {r['precision']} | {r['batch_size']} | "
                f"{r['latency_ms_mean']:.2f} ± {r['latency_ms_std']:.2f} | "
                f"{r['latency_iter_p95_ms']:.2f} | {r['amortized_ms_per_image']:.2f} | "
                f"{r['throughput_mean_ips']:.1f} | {sp} | {r['peak_memory_mb']:.1f} | ok |"
            )
        lines.append("")

    if exp_b:
        lines.extend(["## Experiment B — Precision vs. Reliability", ""])
        lines.append("| Model | Precision | TF32 | Top-1 Acc (%) | Top-5 Acc (%) | Top-1 Agreement (%) | Flips | Logit MAE | Max Abs Err | Cosine Sim | KL Div |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in exp_b.get("records", []):
            if r.get("status") != "ok":
                lines.append(f"| {r['model']} | {r['precision']} | — | — | — | — | — | — | — | — | {r['status']} |")
                continue
            rel = r["reliability"]
            t1 = f"{rel['cand_top1_accuracy'] * 100:.2f}" if rel["cand_top1_accuracy"] is not None else "N/A (syn)"
            t5 = f"{rel['cand_top5_accuracy'] * 100:.2f}" if rel["cand_top5_accuracy"] is not None else "N/A (syn)"
            lines.append(
                f"| {r['model']} | {r['precision']} | {r['tf32_enabled']} | {t1} | {t5} | "
                f"{rel['top1_agreement'] * 100:.2f} | {rel['top1_flip_count']}/{rel['num_samples']} | "
                f"{rel['logit_mae']:.5f} | {rel['logit_max_abs_error']:.4f} | "
                f"{rel['cosine_similarity_mean']:.6f} | {rel['kl_divergence_mean']:.6f} |"
            )
        lines.append("")

    if exp_c:
        lines.extend(["## Experiment C — Region-Level Batched Inference", ""])
        lines.append("| Model | Regions/Img | Strategy | Batches | Total (ms) | Preproc (ms) | Forward (ms) | Regions/s | Speedup | Peak Mem (MiB) | Missing | Order Exact | Top-1 Agree |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
        for r in exp_c.get("records", []):
            p = r["parity"]
            lines.append(
                f"| {r['model']} | {r['regions_per_image']} | {r['strategy']} | {r['num_batches_executed']} | "
                f"{r['total_ms_mean']:.2f} | {r['preprocess_ms_mean']:.2f} | {r['inference_ms_mean']:.2f} | "
                f"{r['regions_per_sec_mean']:.1f} | {r['speedup_vs_sequential']:.2f}× | {r['peak_memory_mb']:.1f} | "
                f"{p['missing_predictions']} | {p['ordering_exact']} | {p['top1_agreement'] * 100:.2f}% |"
            )
        lines.append("")

    if exp_d:
        lines.extend(["## Experiment D — Backend Comparison", ""])
        lines.append("| Model | Precision | Backend | Batch | Export/Compile (ms) | Cold Start (ms) | Steady Lat (ms) | Throughput (img/s) | Speedup | Logit MAE | Status |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in exp_d.get("records", []):
            if r.get("status") != "ok":
                lines.append(
                    f"| {r['model']} | {r['precision']} | {r['backend']} | {r['batch_size']} | — | — | — | — | — | — | {r.get('reason', r['status'])} |"
                )
                continue
            sp = f"{r['speedup_vs_eager']:.2f}×" if r.get("speedup_vs_eager") else "—"
            nd = r["numerical_deviation"]
            lines.append(
                f"| {r['model']} | {r['precision']} | {r['backend']} | {r['batch_size']} | "
                f"{r['export_or_compile_ms']:.1f} | {r['cold_start_ms']:.2f} | {r['steady_latency_ms_mean']:.2f} | "
                f"{r['throughput_mean_ips']:.1f} | {sp} | {nd['logit_mae']:.5f} | ok |"
            )
        lines.append("")

    if exp_e:
        lines.extend(["## Experiment E — Performance Profiling & 2×2 Controlled Ablation", ""])
        lines.append(exp_e.get("bottleneck_diagnosis", ""))
        lines.append("")
        ab_rows = exp_e.get("multitrial_benchmark_ablation") or exp_e.get("ab_comparison", [])
        lines.append(
            "| Variant | Total (ms) | Preprocess (ms) | Forward (ms) | Overhead (ms) | Regions/s | Speedup | Peak Mem (MiB) | Top-1 Agree vs Baseline |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for v in ab_rows:
            agree = v.get("top1_agreement_vs_baseline")
            if agree is None and "numerical_parity_vs_baseline" in v:
                agree = v["numerical_parity_vs_baseline"]["top1_agreement"]
            ovh = v.get(
                "remaining_overhead_ms_mean",
                max(0.0, v["total_ms_mean"] - v["preprocess_ms_mean"] - v["inference_ms_mean"]),
            )
            lines.append(
                f"| {v['variant']} | {v['total_ms_mean']:.2f} ± {v['total_ms_std']:.2f} | "
                f"{v['preprocess_ms_mean']:.2f} | {v['inference_ms_mean']:.2f} | {ovh:.2f} | "
                f"{v['regions_per_sec_mean']:.1f} | {v['speedup_vs_baseline']:.2f}× | "
                f"{v['peak_memory_mb']:.1f} | {(agree or 0.0) * 100:.2f}% |"
            )
        pw = exp_e.get("pairwise_parity", {})
        if pw:
            lines.extend(["", "### Complete Pairwise Numerical Parity Attribution", ""])
            lines.append(
                "| Comparison Pair | Regions | Flips | Top-1 Agree (%) | Top-5 Overlap | Logit MAE | Max Abs Diff | RMSE | Cos Sim | KL Div |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for pair_key, aud in pw.items():
                lines.append(
                    f"| {pair_key} | {aud['num_evaluated_regions']} | {aud['top1_flip_count']} | "
                    f"{aud['top1_agreement'] * 100:.2f} | {aud['top5_overlap_mean']:.4f} | "
                    f"{aud['mean_abs_logit_diff']:.6f} | {aud['max_abs_logit_diff']:.5f} | "
                    f"{aud['logit_rmse']:.6f} | {aud['cosine_similarity_mean']:.6f} | "
                    f"{aud['kl_divergence_mean']:.8f} |"
                )
        lines.append("")

    if exp_f:
        lines.extend(["## Experiment F — Confidence-Aware Adaptive Precision Inference", ""])
        lines.append(
            f"- **Reference Precision**: {exp_f.get('reference_precision')} | "
            f"**Dataset**: `{exp_f.get('dataset')}` | **TF32 Allowed**: {exp_f.get('reference_tf32_state', {}).get('tf32_matmul_allowed')}"
        )
        lines.append(f"- **Data Reuse Disclosure**: {exp_f.get('data_reuse_disclosure', '')}")
        lines.append("")
        sig_rows = exp_f.get("signal_discriminative_power", [])
        if sig_rows:
            lines.extend(["### Observable Confidence Signal Discriminative Power (Held-Out Eval)", ""])
            lines.append("| Model | Low Precision | Signal | Oracle-Only | Eval Flips / N | AUROC | Avg Precision |")
            lines.append("|---|---|---|---|---:|---:|---:|")
            for sr in sig_rows:
                ev = sr.get("eval", {})
                auroc = f"{ev['auroc']:.4f}" if ev.get("auroc") is not None else "N/A"
                ap = f"{ev['average_precision']:.4f}" if ev.get("average_precision") is not None else "N/A"
                lines.append(
                    f"| {sr['model']} | {sr['low_precision']} | `{sr['signal']}` | {sr['oracle_only']} | "
                    f"{ev.get('num_flips', 0)}/{ev.get('num_samples', 0)} | {auroc} | {ap} |"
                )
            lines.append("")

        online = exp_f.get("online_systems_benchmark", [])
        if online:
            lines.extend(["### Real Online Executed Adaptive Inference (Representative Batch Size B=32)", ""])
            lines.append(
                "| Model | Low Prec | Policy | Fallback (%) | Real Lat (ms) | Linear Est (ms) | Throughput (img/s) | Speedup vs FP32 | Peak Mem (MiB) | Copy Overhead (MiB) |"
            )
            lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
            rep_rows = [r for r in online if r.get("batch_size") == 32] or online[:24]
            for r in rep_rows:
                lines.append(
                    f"| {r['model']} | {r['low_precision']} | `{r['policy_name']}` | "
                    f"{r['fallback_rate'] * 100:.2f} | {r['total_ms_mean']:.2f} ± {r['total_ms_std']:.2f} | "
                    f"{r['theoretical_linear_cost_ms']:.2f} | {r['throughput_ips_mean']:.1f} | "
                    f"{r['speedup_vs_fp32']:.2f}× | {r['peak_memory_mb']:.1f} | "
                    f"{r['model_copy_overhead_mb']:.1f} |"
                )
            lines.append("")

    if exp_f2:
        lines.extend(["## Experiment F2 — Shared-Image + Batched Focal-Crop Region Workload", ""])
        lines.append(f"- **Evidence Scope**: {exp_f2.get('evidence_scope', '')}")
        bsum = exp_f2.get("box_count_summary", {})
        lines.append(
            f"- **Dataset**: `{exp_f2.get('dataset')}` ({bsum.get('num_images', '?')} images, "
            f"{bsum.get('total_regions', '?')} GT regions, mean {bsum.get('mean_boxes_per_image', 0.0):.1f}/img)"
        )
        vsa = exp_f2.get("view_disagreement_signal_analysis", {})
        if vsa:
            lines.append(
                f"- **View-Disagreement Signal Check**: Spearman ρ = {vsa.get('spearman_rho', 0.0):.4f} "
                f"(p = {vsa.get('p_value', 1.0):.4f}) against FP16 L2 feature drift "
                f"(mean drift = {vsa.get('mean_fp16_feature_l2_drift', 0.0):.5f})."
            )
        lines.append("")
        lines.append(
            "| Config | Mode | Crop B | Precision | Total (ms) | Full-Img (ms) | Crops (ms) | Fallback (ms) | Regions/s | Speedup | Peak Mem (MiB) | Feature Cos |"
        )
        lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in exp_f2.get("records", []):
            par = r.get("parity", {})
            cos_s = f"{par['feature_cosine_mean']:.6f}" if par.get("feature_cosine_mean") is not None else "—"
            lines.append(
                f"| `{r['config_label']}` | {r['mode']} | {r['crop_batch_size']} | {r['precision']} | "
                f"{r['total_ms_mean']:.1f} ± {r['total_ms_std']:.1f} | {r['full_image_encode_ms_mean']:.1f} | "
                f"{r['focal_crop_encode_ms_mean']:.1f} | {r['fallback_ms_mean']:.1f} | "
                f"{r['regions_per_sec_mean']:.1f} | {r['speedup_vs_sequential']:.2f}× | "
                f"{r['peak_memory_mb']:.1f} | {cos_s} |"
            )
        lines.append("")

    if exp_g:
        lines.extend(["## Experiment G — GPU Telemetry & FP32 Baseline Stability", ""])
        pa = exp_g.get("primary_analysis", {})
        ra = pa.get("regression_audit", {})
        if pa.get("condition_summaries"):
            lines.append(
                f"- **Primary Workload**: `{exp_g.get('primary_model')}` B={exp_g.get('primary_batch_size')} | "
                f"**Sessions**: {pa.get('num_sessions', '?')} | **Total Trials**: {pa.get('total_trials', '?')} | "
                f"**Overall Stability Verdict**: `{ra.get('overall_status', 'N/A')}`"
            )
            tov = exp_g.get("telemetry_overhead")
            if tov:
                lines.append(
                    f"- **Telemetry Overhead (`{tov.get('backend_name')}`, {tov.get('interval_ms')} ms)**: "
                    f"`{tov.get('relative_overhead_pct', 0.0):+.3f}%` "
                    f"(95% CI `[{tov.get('relative_overhead_ci95_low_pct')}, {tov.get('relative_overhead_ci95_high_pct')}]%`, "
                    f"effective `{tov.get('effective_sampling_hz', 0.0):.1f}` Hz)"
                )
            lines.append("")
            lines.append(
                "| Condition | N | Mean (ms) | Median (ms) | Std (ms) | CV (%) | 95% CI (ms) | Δ vs G0 (%) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---|---:|")
            for cond, summ in sorted(pa.get("condition_summaries", {}).items()):
                pcomp = pa.get("paired_comparisons", {}).get(cond)
                rel_s = f"{pcomp['pooled_relative_diff_pct']:+.2f}%" if pcomp else "0.00% (ref)"
                ci_s = (
                    f"[{summ['ci95_low']:.1f}, {summ['ci95_high']:.1f}]"
                    if summ.get("ci95_low") is not None and summ.get("ci95_high") is not None
                    else "N/A"
                )
                lines.append(
                    f"| `{cond}` | {summ['n_samples']} | {summ['mean']:.2f} | {summ['median']:.2f} | "
                    f"{summ['std']:.2f} | {summ['cv_pct']:.2f} | {ci_s} | {rel_s} |"
                )
            lines.append("")

        reeval = exp_g.get("adaptive_reevaluation", {})
        if reeval:
            from vision_bench.metrics.stability import audit_historical_adaptive_reevaluation

            lines.extend(["### Controlled Adaptive Precision Re-evaluation (250-Image Timing Subset)", ""])
            lines.append(
                "| Model | Strict FP32 (ms) | Static BF16 AMP (ms) | Adaptive τ=0.02 (ms) | Static Speedup | Adaptive Speedup | Overhead vs Static (%) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            unverifiable_models: list[str] = []
            suppressed_notes: list[str] = []
            comparable_per_sess: list[tuple[str, dict[str, Any]]] = []
            for rm, rd in reeval.items():
                hist_audit = audit_historical_adaptive_reevaluation(rd)
                is_suppressed = (
                    rd.get("comparability_valid") is False
                    or rd.get("policy_summaries") is None
                    or rd.get("pooled_estimates_status") == "suppressed_non_comparable"
                    or hist_audit.get("status") == "FAIL"
                )
                if is_suppressed:
                    n_disc = len(rd.get("comparability_discrepancies") or hist_audit.get("discrepancies") or [])
                    lines.append(
                        f"| `{rm}` | *Suppressed* | *Suppressed* | *Suppressed* | "
                        f"*Suppressed* | *Suppressed (non-comparable, {n_disc} issue(s))* | *Suppressed* |"
                    )
                    suppressed_notes.append(
                        f"- **`{rm}`**: Pooled speedups, confidence intervals, and paired statistics "
                        f"suppressed because cross-session comparability failed (`{n_disc}` discrepancy/discrepancies)."
                    )
                    continue
                if rd.get("per_session_summaries"):
                    comparable_per_sess.append((rm, rd))
                if hist_audit.get("historical_legacy_schema") and hist_audit.get("status") == "UNVERIFIABLE":
                    unverifiable_models.append(
                        f"`{rm}` (missing legacy fields: {', '.join(hist_audit.get('unverifiable_fields', []))})"
                    )
                lp = rd["low_precision"]
                tau = rd["margin_threshold"]
                ps = rd["policy_summaries"]
                sp_ci = rd.get("adaptive_speedup_ci95")
                sp_str = (
                    f"{rd['adaptive_speedup_vs_matched_fp32']:.3f}× `[{sp_ci[0]:.3f}, {sp_ci[1]:.3f}]`"
                    if isinstance(sp_ci, list) and len(sp_ci) == 2
                    else f"{rd['adaptive_speedup_vs_matched_fp32']:.3f}×"
                )
                lines.append(
                    f"| `{rm}` | {ps['strict_fp32']['mean']:.2f} | {ps[f'static_{lp}']['mean']:.2f} | "
                    f"{ps[f'adaptive_{lp}_margin_{tau:g}']['mean']:.2f} | "
                    f"{rd['static_speedup_vs_matched_fp32']:.3f}× | {sp_str} | "
                    f"{rd['adaptive_overhead_vs_static_pct']:+.2f}% |"
                )
            lines.append("")
            if suppressed_notes:
                lines.extend(suppressed_notes)
                lines.append("")
            if unverifiable_models:
                lines.append(
                    "> **Historical Schema Comparability Note**: Present trial-level pairing passed, "
                    "but per-session TF32/fingerprint/reliability metadata was not persisted in this "
                    "historical artifact and is explicitly `UNVERIFIABLE`: "
                    + "; ".join(unverifiable_models)
                    + "."
                )
                lines.append("")

            # Per-session breakdown only for comparable, non-suppressed models with full per-session metadata
            if comparable_per_sess:
                lines.extend(["#### Per-Session Adaptive Re-evaluation Breakdown", ""])
                lines.append(
                    "| Model | Session | PID | Strict FP32 (ms) | Static BF16 (ms) | Adaptive τ=0.02 (ms) | Adaptive Speedup | Flips (Static / Adapt) | Mean Temp (°C) | Mean Clock (MHz) | Clock Events | FP32 Stability |"
                )
                lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|")
                for rm, rd in comparable_per_sess:
                    lp = rd["low_precision"]
                    tau = rd["margin_threshold"]
                    stat_k = f"static_{lp}"
                    adap_k = f"adaptive_{lp}_margin_{float(tau):g}"
                    stab_st = (rd.get("fp32_stability_audit") or {}).get("overall_status", "N/A")
                    for ps_row in rd.get("per_session_summaries", []):
                        pm = ps_row.get("policy_summaries") or {}
                        r250 = ps_row.get("reliability_250") or {}
                        to = ps_row.get("telemetry_overview") or {}
                        f_m = pm.get("strict_fp32", {}).get("mean")
                        s_m = pm.get(stat_k, {}).get("mean")
                        a_m = pm.get(adap_k, {}).get("mean")
                        a_sp = ps_row.get("adaptive_speedup_vs_fp32")
                        fl_s = r250.get(stat_k, {}).get("residual_top1_flips_vs_fp32", "?")
                        fl_a = r250.get(adap_k, {}).get("residual_top1_flips_vs_fp32", "?")
                        t_s = f"{to['temp_c_mean']:.1f}" if to.get("temp_c_mean") is not None else "N/A"
                        c_s = f"{to['sm_clock_mhz_mean']:.0f}" if to.get("sm_clock_mhz_mean") is not None else "N/A"
                        ev_s = ", ".join(to.get("clock_event_reasons") or []) or "none"
                        lines.append(
                            f"| `{rm}` | `{ps_row.get('session_id')}` | {ps_row.get('pid')} | "
                            f"{f_m:.2f} | {s_m:.2f} | {a_m:.2f} | {a_sp:.3f}× | "
                            f"{fl_s} / {fl_a} | {t_s} | {c_s} | `{ev_s}` | `{stab_st}` |"
                        )
                lines.append("")

    if exp_g6:
        lines.extend(["## Experiment G6 — Isolated-Process Memory Residency Ablation", ""])
        lines.append(
            f"- **Model**: `{exp_g6.get('model')}` B={exp_g6.get('batch_size')} | "
            f"**Timing Subset Fingerprint**: `{exp_g6.get('timing_subset_fingerprint')}` | "
            f"**Independent Balanced Blocks**: {exp_g6.get('num_blocks')} | "
            f"**Trials/Process**: {exp_g6.get('trials_per_process')} | "
            f"**Unique OS PIDs**: {len(set(exp_g6.get('pids', [])))}"
        )
        lines.append(
            "- **Primary Independent Unit**: Isolated OS subprocess (one process per `(block, condition)`). "
            "Within-process trials are reported separately and are not treated as independent processes."
        )
        lines.append("")
        lines.append(
            "| Condition | Processes | Process Mean (ms) | Between-Proc SD (ms) | Within-Proc SD (ms) | Post-Residency Alloc (MiB) | Peak Alloc (MiB) | Peak Reserved (MiB) | NVML Used Max (MiB) | Max Logit Diff |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        psums = exp_g6.get("process_level_summaries", {})
        msums = exp_g6.get("memory_lifecycle_summary", {})
        par = exp_g6.get("parity_summary", {})
        for cond in sorted(psums.keys()):
            ps = psums[cond]
            ms = msums.get(cond, {})
            pv = par.get(cond, {})
            nvml_s = (
                f"{ms['during_timed_nvml_used_mb_max']:.1f}"
                if ms.get("during_timed_nvml_used_mb_max") is not None
                else "N/A"
            )
            lines.append(
                f"| `{cond}` | {ps.get('num_processes', '?')} | {ps.get('process_mean_ms', 0.0):.2f} | "
                f"{ps.get('between_process_std_ms', 0.0):.2f} | {ps.get('within_process_std_ms', 0.0):.2f} | "
                f"{ms.get('after_extra_residency_allocated_mb_mean', 0.0):.1f} | "
                f"{ms.get('during_timed_peak_allocated_mb_mean', 0.0):.1f} | "
                f"{ms.get('during_timed_peak_reserved_mb_mean', 0.0):.1f} | {nvml_s} | "
                f"{pv.get('max_abs_logit_diff', 0.0):.2e} |"
            )
        lines.append("")

    if exp_h:
        lines.extend(["## Experiment H — Linux Container & Native Triton `torch.compile` Validation", ""])
        lines.append(
            f"- **Runtime**: `{exp_h.get('os_platform')}` | **In Container**: {exp_h.get('in_container')} "
            f"(`{exp_h.get('container_runtime') or 'host'}`) | **PyTorch**: `{exp_h.get('pytorch_version')}` | "
            f"**Triton**: `{exp_h.get('triton_version') or 'N/A'}`"
        )
        lines.append("")
        lines.append(
            "| Model | B | N | Mode | Cold + 1st Pass (s) | Steady Mean (ms) | CV (%) | Throughput (img/s) | Speedup vs FP32 (95% CI) | Speedup vs BF16 Eager | Flips vs FP32 |"
        )
        lines.append("|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|")
        for r in exp_h.get("records", []):
            sf = r.get("speedup_vs_eager_fp32")
            sf_lo = r.get("speedup_vs_eager_fp32_ci95_low")
            sf_hi = r.get("speedup_vs_eager_fp32_ci95_high")
            sf_s = (
                f"{sf:.2f}× `[{sf_lo:.2f}, {sf_hi:.2f}]`"
                if (sf is not None and sf_lo is not None and sf_hi is not None)
                else (f"{sf:.2f}×" if sf is not None else "—")
            )
            sb = r.get("speedup_vs_eager_bf16")
            sb_s = f"{sb:.2f}×" if sb is not None else "—"
            fl_s = str(r.get("vs_fp32_top1_flips")) if r.get("vs_fp32_top1_flips") is not None else "—"
            lines.append(
                f"| `{r['model']}` | {r['batch_size']} | {r['num_samples']} | `{r['mode']}` | "
                f"{r['cold_first_pass_s']:.2f} | {r['mean_ms']:.2f} | {r['cv_pct']:.2f} | "
                f"{r['throughput_ips']:.1f} | {sf_s} | {sb_s} | {fl_s} |"
            )
        lines.append("")

    if figures:
        lines.extend(["## Generated Figures", ""])
        for fig_p in sorted(p for p in figures if p.suffix == ".png"):
            lines.append(f"- `{fig_p.name}` (vector sibling: `{fig_p.with_suffix('.svg').name}`)")
        lines.append("")

    report_filename = "report_unverified.md" if unverified_diagnostic else "report.md"
    report_path = input_dir / report_filename
    write_text_canonical(report_path, "\n".join(lines) + "\n")
    return report_path


def _extract_historical_fp32_from_exp_f(
    exp_f_payload: dict[str, Any],
    *,
    model: str,
    batch_size: int,
) -> dict[str, list[float]] | None:
    cand_hist: dict[str, list[float]] = {}
    for rec in exp_f_payload.get("online_systems_benchmark", []):
        if (
            rec.get("model") == model
            and rec.get("batch_size") == batch_size
            and rec.get("policy_name") == "fp32_only"
            and rec.get("raw_trial_total_ms")
        ):
            cand_hist[str(rec["low_precision"])] = [float(x) for x in rec["raw_trial_total_ms"]]
    return cand_hist or None


def _load_verified_historical_exp_f(
    historical_results_dir: Path,
    *,
    model: str,
    batch_size: int,
    allow_unverified: bool,
) -> tuple[dict[str, list[float]] | None, dict[str, Any]]:
    """Strictly verify an explicitly provided historical results directory before reading Experiment F.

    Never reads from implicit CWD paths and NEVER returns unverified historical data for plotting.
    In formal mode (`allow_unverified=False`), raises ProvenanceIntegrityError on any validation failure.
    In diagnostic mode (`allow_unverified=True`), omits invalid historical data and records structured errors.
    """
    hist_dir = Path(historical_results_dir)
    if not hist_dir.exists() or not hist_dir.is_dir():
        err_msg = f"Explicit historical results directory not found: {hist_dir}"
        issue = IntegrityIssue(
            experiment="exp_f_adaptive_precision",
            artifact_path=str(hist_dir),
            issue_type="missing_historical_results_dir",
            expected="existing verified results directory containing suite_manifest.json",
            actual="directory does not exist",
            recovery_action="Provide a valid --historical-results-dir or omit it to generate a standalone Experiment G report.",
            detail=err_msg,
        )
        rep = ProvenanceValidationReport(
            results_dir=str(hist_dir),
            has_suite_manifest=False,
            is_valid=False,
            errors=[err_msg],
            integrity_issues=[issue],
        )
        if not allow_unverified:
            raise ProvenanceIntegrityError(rep)
        return None, {
            "status": "omitted_unverified",
            "source_dir": str(hist_dir),
            "integrity_valid": False,
            "errors": [err_msg],
            "note": "Explicit historical results directory was missing; unverified historical comparison omitted.",
        }

    hist_audit = validate_suite_manifest(hist_dir)
    if not (hist_audit.has_suite_manifest and hist_audit.is_valid):
        if not allow_unverified:
            raise ProvenanceIntegrityError(hist_audit)
        return None, {
            "status": "omitted_unverified",
            "source_dir": str(hist_dir),
            "integrity_valid": False,
            "artifacts_verified": hist_audit.artifacts_verified,
            "artifacts_checked": hist_audit.artifacts_checked,
            "errors": list(hist_audit.errors),
            "warnings": list(hist_audit.warnings),
            "note": "Historical results directory failed provenance validation; unverified historical comparison omitted from figures.",
        }

    hist_manifest = load_suite_manifest(hist_dir)
    entry = hist_manifest.get("experiments", {}).get("exp_f_adaptive_precision")
    if not isinstance(entry, dict) or entry.get("status") != "completed":
        err_msg = (
            f"Verified historical directory '{hist_dir}' does not contain an active completed "
            "'exp_f_adaptive_precision' entry in suite_manifest.json."
        )
        issue = IntegrityIssue(
            experiment="exp_f_adaptive_precision",
            artifact_path=str(hist_dir / "suite_manifest.json"),
            issue_type="missing_historical_experiment_f",
            expected="active completed exp_f_adaptive_precision entry in suite_manifest.json",
            actual="missing or non-completed",
            recovery_action="Verify that exp_f_adaptive_precision is registered in the historical suite_manifest.json.",
            detail=err_msg,
        )
        rep = ProvenanceValidationReport(
            results_dir=str(hist_dir),
            has_suite_manifest=True,
            is_valid=False,
            experiments_audited=hist_audit.experiments_audited,
            artifacts_checked=hist_audit.artifacts_checked,
            artifacts_verified=hist_audit.artifacts_verified,
            errors=[err_msg],
            integrity_issues=[issue],
        )
        if not allow_unverified:
            raise ProvenanceIntegrityError(rep)
        return None, {
            "status": "omitted_unverified",
            "source_dir": str(hist_dir),
            "integrity_valid": False,
            "errors": [err_msg],
            "note": "No active completed Experiment F entry found in historical suite_manifest.json; historical comparison omitted.",
        }

    prim_rel = entry.get("primary_artifact")
    prim_art = next(
        (
            a
            for a in entry.get("artifacts", [])
            if isinstance(a, dict) and a.get("relative_path") == prim_rel and a.get("role") == "raw_json"
        ),
        None,
    )
    if not isinstance(prim_rel, str) or prim_art is None:
        err_msg = f"Historical exp_f_adaptive_precision entry lacks a verified raw_json primary_artifact in '{hist_dir}'."
        issue = IntegrityIssue(
            experiment="exp_f_adaptive_precision",
            artifact_path=str(prim_rel),
            issue_type="invalid_historical_primary_artifact",
            expected="registered raw_json primary_artifact with valid sha256",
            actual=str(prim_rel),
            recovery_action="Repair historical suite_manifest.json artifact registration.",
            detail=err_msg,
        )
        rep = ProvenanceValidationReport(
            results_dir=str(hist_dir),
            has_suite_manifest=True,
            is_valid=False,
            errors=[err_msg],
            integrity_issues=[issue],
        )
        if not allow_unverified:
            raise ProvenanceIntegrityError(rep)
        return None, {
            "status": "omitted_unverified",
            "source_dir": str(hist_dir),
            "integrity_valid": False,
            "errors": [err_msg],
        }

    hist_json_path = hist_dir / prim_rel
    hf_payload = json.loads(hist_json_path.read_text(encoding="utf-8"))
    hist_fp32 = _extract_historical_fp32_from_exp_f(hf_payload, model=model, batch_size=batch_size)
    return hist_fp32, {
        "status": "verified",
        "source_dir": str(hist_dir),
        "integrity_valid": True,
        "artifacts_verified": hist_audit.artifacts_verified,
        "artifacts_checked": hist_audit.artifacts_checked,
        "run_id": entry.get("run_id"),
        "primary_artifact": prim_rel,
        "sha256": prim_art.get("sha256"),
        "size_bytes": prim_art.get("size_bytes"),
        "warnings": list(hist_audit.warnings),
        "matched_model_batch": hist_fp32 is not None,
    }


def generate_all_reports_and_figures(
    input_dir: str | Path,
    figures_dir: str | Path | None = None,
    allow_unverified: bool = False,
    historical_results_dir: str | Path | None = None,
) -> tuple[Path, list[Path]]:
    """Read verified experiment JSONs from input_dir and generate figures + Markdown report.

    Formal Report Contract (`allow_unverified=False`, default):
    - Requires a valid suite_manifest.json with at least one completed, integrity-verified
      active experiment (`provenance_audit.is_valid == True`).
    - Reads ONLY active, completed `primary_artifact` files explicitly registered in
      suite_manifest.json — NEVER falls back to unregistered directory files, CWD implicit
      paths, or rglob scans.
    - External historical Experiment F data for Figure 16 is loaded ONLY when
      `historical_results_dir` is explicitly provided AND passes full read-only
      suite_manifest + SHA-256 + per-run provenance verification.

    Diagnostic Mode (`allow_unverified=True`):
    - When integrity validation fails (or manifest is missing/corrupted), writes to
      `report_unverified.md` and an isolated `figures_unverified/` subdirectory — even
      when `figures_dir` is explicitly supplied — so previously verified formal reports,
      SVGs, and PNGs can never be overwritten.
    - Invalid historical references are omitted with structured warnings and are never plotted.
    """
    in_path = Path(input_dir)
    if not in_path.exists():
        raise FileNotFoundError(f"Results directory not found: {in_path}")

    # Strictly read-only provenance & artifact integrity audit
    provenance_audit = validate_suite_manifest(in_path)
    is_verified = (
        provenance_audit.has_suite_manifest
        and provenance_audit.is_valid
        and len(provenance_audit.experiments_audited) > 0
    )

    if not is_verified and not allow_unverified:
        raise ProvenanceIntegrityError(provenance_audit)

    manifest_exps: dict[str, Any] = {}
    if provenance_audit.has_suite_manifest:
        try:
            manifest_exps = load_suite_manifest(in_path).get("experiments", {})
        except Exception:
            manifest_exps = {}

    unverified_mode = not is_verified

    def _find_verified_experiment(exp_key: str, fname: str) -> Path | None:
        if not unverified_mode:
            # Formal mode: STRICTLY manifest-registered, completed active primary_artifact ONLY!
            entry = manifest_exps.get(exp_key)
            if (
                isinstance(entry, dict)
                and entry.get("status") == "completed"
                and isinstance(entry.get("primary_artifact"), str)
            ):
                cand = in_path / entry["primary_artifact"]
                return cand if cand.exists() else None
            return None

        # Explicit --allow-unverified diagnostic mode only:
        entry = manifest_exps.get(exp_key)
        if isinstance(entry, dict) and isinstance(entry.get("primary_artifact"), str):
            cand = in_path / entry["primary_artifact"]
            if cand.exists():
                return cand
        direct = in_path / fname
        if direct.exists():
            return direct
        return None

    def _find_env_file() -> Path | None:
        # Prefer active run's environment.json when verified, else top-level environment.json
        for entry in manifest_exps.values():
            if not isinstance(entry, dict):
                continue
            for art in entry.get("artifacts", []):
                if isinstance(art, dict) and art.get("role") == "environment":
                    cand = in_path / str(art.get("relative_path", ""))
                    if cand.exists():
                        return cand
        direct = in_path / "environment.json"
        return direct if direct.exists() else None

    env = _load_json_if_exists(p) if (p := _find_env_file()) else None
    exp_a = _load_json_if_exists(p) if (p := _find_verified_experiment("exp_a_batch_scaling", "exp_a_batch_scaling.json")) else None
    exp_b = _load_json_if_exists(p) if (p := _find_verified_experiment("exp_b_precision_reliability", "exp_b_precision_reliability.json")) else None
    exp_c = _load_json_if_exists(p) if (p := _find_verified_experiment("exp_c_region_batching", "exp_c_region_batching.json")) else None
    exp_d = _load_json_if_exists(p) if (p := _find_verified_experiment("exp_d_backend_comparison", "exp_d_backend_comparison.json")) else None
    exp_e = _load_json_if_exists(p) if (p := _find_verified_experiment("exp_e_profiling", "exp_e_profiling.json")) else None
    exp_f = _load_json_if_exists(p) if (p := _find_verified_experiment("exp_f_adaptive_precision", "exp_f_adaptive_precision.json")) else None
    exp_f2 = _load_json_if_exists(p) if (p := _find_verified_experiment("exp_f2_region_workload", "exp_f2_region_workload.json")) else None
    exp_g = _load_json_if_exists(p) if (p := _find_verified_experiment("exp_g_baseline_stability", "exp_g_baseline_stability.json")) else None
    exp_g6 = _load_json_if_exists(p) if (p := _find_verified_experiment("exp_g6_isolated_residency", "exp_g6_isolated_residency.json")) else None
    exp_h = _load_json_if_exists(p) if (p := _find_verified_experiment("exp_h_linux_compile", "exp_h_linux_compile.json")) else None

    # Validate explicit external historical reference BEFORE writing any formal artifacts!
    hist_fp32: dict[str, list[float]] | None = None
    historical_provenance: dict[str, Any] | None = None
    if exp_g:
        g_model = str(exp_g.get("primary_model", "vit_b_16"))
        g_bs = int(exp_g.get("primary_batch_size", 32))
        if historical_results_dir is not None:
            hist_fp32, historical_provenance = _load_verified_historical_exp_f(
                Path(historical_results_dir),
                model=g_model,
                batch_size=g_bs,
                allow_unverified=allow_unverified,
            )
        elif exp_f is not None and not unverified_mode:
            # Same verified input_dir already contains verified Experiment F
            hist_fp32 = _extract_historical_fp32_from_exp_f(exp_f, model=g_model, batch_size=g_bs)
            f_entry = manifest_exps.get("exp_f_adaptive_precision", {})
            f_prim = f_entry.get("primary_artifact")
            f_sha = next(
                (a.get("sha256") for a in f_entry.get("artifacts", []) if isinstance(a, dict) and a.get("relative_path") == f_prim),
                None,
            )
            historical_provenance = {
                "status": "verified",
                "source_dir": str(in_path),
                "integrity_valid": True,
                "artifacts_verified": provenance_audit.artifacts_verified,
                "artifacts_checked": provenance_audit.artifacts_checked,
                "run_id": f_entry.get("run_id"),
                "primary_artifact": f_prim,
                "sha256": f_sha,
            }
        else:
            historical_provenance = {
                "status": "not_provided",
                "note": (
                    "No external --historical-results-dir was specified; Experiment G report and "
                    "Figure 16 were generated standalone without historical Experiment F overlays."
                ),
            }

    if unverified_mode:
        if figures_dir is not None:
            req_figs = Path(figures_dir)
            out_figs = req_figs / "figures_unverified"
            logger.warning(
                "Unverified diagnostic mode: isolating figures in %s instead of %s to protect formal figures.",
                out_figs,
                req_figs,
            )
        else:
            out_figs = in_path / "figures_unverified"
    else:
        out_figs = Path(figures_dir) if figures_dir is not None else (in_path / "figures")
    out_figs.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    generated.extend(generate_architecture_diagram(out_figs / "system_architecture"))

    if exp_a:
        generated.extend(plot_throughput_vs_batch_size(exp_a, out_figs))
        generated.extend(plot_latency_vs_batch_size(exp_a, out_figs))
        generated.extend(plot_memory_vs_batch_size(exp_a, out_figs))
        generated.extend(plot_pareto_frontier(exp_a, out_figs))
    if exp_b:
        generated.extend(plot_precision_vs_agreement(exp_b, out_figs))
        generated.extend(plot_flip_rate_vs_margin(exp_b, out_figs))
    if exp_c:
        generated.extend(plot_region_batching(exp_c, out_figs))
    if exp_d:
        generated.extend(plot_backend_speedup(exp_d, out_figs))
    if exp_e:
        generated.extend(plot_profiling_ab(exp_e, out_figs))
    if exp_f:
        generated.extend(plot_adaptive_risk_throughput_pareto(exp_f, out_figs))
        generated.extend(plot_fallback_vs_residual_disagreement(exp_f, out_figs))
        generated.extend(plot_threshold_vs_latency(exp_f, out_figs))
        generated.extend(plot_policy_comparison_architectures(exp_f, out_figs))
        generated.extend(plot_adaptive_runtime_overhead(exp_f, out_figs))
    if exp_f2:
        generated.extend(plot_region_workload_scaling(exp_f2, out_figs))
    if exp_g:
        tel_p: Path | None = None
        g_entry = manifest_exps.get("exp_g_baseline_stability")
        if isinstance(g_entry, dict):
            for art in g_entry.get("artifacts", []):
                if isinstance(art, dict) and art.get("role") == "telemetry_samples_json":
                    cand_tel = in_path / str(art.get("relative_path", ""))
                    if cand_tel.exists():
                        tel_p = cand_tel
                        break
        if tel_p is None and unverified_mode:
            cand_tel = in_path / "exp_g_telemetry_samples.json"
            if cand_tel.exists():
                tel_p = cand_tel
        tel_bundle = _load_json_if_exists(tel_p) if tel_p is not None else None
        generated.extend(plot_fp32_baseline_contexts(exp_g, out_figs, historical_fp32=hist_fp32))
        generated.extend(plot_gpu_telemetry_timeline(exp_g, tel_bundle, out_figs))
        generated.extend(plot_order_and_cross_session(exp_g, out_figs))
        generated.extend(plot_timing_methodology_comparison(exp_g, out_figs))
        generated.extend(plot_adaptive_controlled_reeval(exp_g, out_figs))
    if exp_g6:
        generated.extend(plot_isolated_residency_ablation(exp_g6, out_figs))
    if exp_h:
        generated.extend(plot_linux_docker_triton_compile(exp_h, out_figs))

    report_path = _write_markdown_report(
        input_dir=in_path,
        figures=generated,
        env=env,
        exp_a=exp_a,
        exp_b=exp_b,
        exp_c=exp_c,
        exp_d=exp_d,
        exp_e=exp_e,
        provenance_audit=provenance_audit,
        exp_f=exp_f,
        exp_f2=exp_f2,
        exp_g=exp_g,
        exp_g6=exp_g6,
        exp_h=exp_h,
        unverified_diagnostic=unverified_mode,
        figures_dir=out_figs,
        primary_manifest_exps=manifest_exps,
        historical_provenance=historical_provenance,
    )
    logger.info("Generated %d figure files and report at %s", len(generated), report_path)
    return report_path, generated
