"""Publication-grade figures for Experiment F (Adaptive Precision) and Experiment F2 (Region Workloads)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vision_bench.visualization.style import (
    PALETTE,
    SERIES_COLORS,
    SERIES_MARKERS,
    apply_publication_style,
    save_figure,
)

MODEL_LABELS = {
    "resnet50": "ResNet-50",
    "vit_b_16": "ViT-B/16",
    "mobilenet_v3_large": "MobileNetV3-L",
}

PRECISION_LABELS = {
    "fp16_amp": "FP16 AMP",
    "bf16_amp": "BF16 AMP",
    "fp16_cast": "FP16 Cast",
    "bf16_cast": "BF16 Cast",
}

POLICY_SHORT_LABELS = {
    "fp32_only": "FP32 Ref",
    "static_low": "Static Low",
    "adaptive_margin_0.02": "Margin τ=0.02",
    "adaptive_margin_0.10": "Margin τ=0.10",
    "adaptive_calibrated_eps0.10pct": "Calib. ε=0.1%",
    "adaptive_logit_gap_eps0.10pct": "LogitGap ε=0.1%",
}

SIGNAL_LABELS = {
    "margin": "Low-Prec Margin",
    "max_prob": "Max Softmax Prob",
    "neg_entropy": "Neg. Entropy",
    "logit_gap": "Top-2 Logit Gap",
    "oracle_fp32_margin": "Oracle FP32 Margin (Non-Deployable)",
}


def _choose_primary_low_prec(df_online: pd.DataFrame) -> str:
    """Prefer bf16_amp when available (higher flip signal), else fp16_amp or first available."""
    avail = list(dict.fromkeys(df_online["low_precision"].tolist()))
    for pref in ("bf16_amp", "fp16_amp", "bf16_cast", "fp16_cast"):
        if pref in avail:
            return pref
    return avail[0]


def _pick_representative_batch_size(df_online: pd.DataFrame) -> int:
    avail = sorted(df_online["batch_size"].unique().tolist())
    for pref in (32, 16, 64, 8, 1):
        if pref in avail:
            return pref
    return avail[-1]


def _match_offline_disagreement(
    exp_f: dict[str, Any],
    model: str,
    low_prec: str,
    online_policy_name: str,
) -> tuple[float | None, float | None, float | None]:
    """Map an online policy name to its full held-out (n=2,747) residual disagreement & Wilson CI."""
    mapping = {
        "fp32_only": "policy_a_fp32_reference",
        "static_low": "policy_b_static_low",
        "adaptive_margin_0.02": "policy_c_margin_0.02",
        "adaptive_margin_0.10": "policy_c_margin_0.1",
        "adaptive_calibrated_eps0.10pct": "policy_d_calibrated_eps_0.10pct",
        "adaptive_logit_gap_eps0.10pct": "policy_e_logit_gap_eps_0.10pct",
    }
    target = mapping.get(online_policy_name)
    if target is None:
        return None, None, None
    for rec in exp_f.get("records", []):
        if (
            rec.get("status") == "ok"
            and rec.get("model") == model
            and rec.get("low_precision") == low_prec
            and rec.get("policy_name") == target
        ):
            return (
                float(rec["residual_disagreement_rate"]) * 100.0,
                float(rec["residual_disagreement_wilson_low"]) * 100.0,
                float(rec["residual_disagreement_wilson_high"]) * 100.0,
            )
    return None, None, None


def plot_adaptive_risk_throughput_pareto(exp_f: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 10: Risk-Throughput Pareto Frontier across deployable policies and architectures."""
    online = exp_f.get("online_systems_benchmark", [])
    if not online:
        return []

    apply_publication_style()
    df = pd.DataFrame(online)
    models = list(dict.fromkeys(df["model"].tolist()))
    precs = [p for p in ("fp16_amp", "bf16_amp") if p in set(df["low_precision"])]
    if not precs:
        precs = list(dict.fromkeys(df["low_precision"].tolist()))[:2]
    rep_bs = _pick_representative_batch_size(df)

    fig, axes = plt.subplots(
        len(precs),
        len(models),
        figsize=(5.2 * len(models), 4.1 * len(precs) + 0.6),
        squeeze=False,
    )

    policy_order = [
        "fp32_only",
        "static_low",
        "adaptive_margin_0.02",
        "adaptive_margin_0.10",
        "adaptive_calibrated_eps0.10pct",
        "adaptive_logit_gap_eps0.10pct",
    ]
    legend_handles = None
    legend_labels = None

    for r_idx, prec in enumerate(precs):
        for c_idx, model in enumerate(models):
            ax = axes[r_idx, c_idx]
            sub = df[
                (df["model"] == model)
                & (df["low_precision"] == prec)
                & (df["batch_size"] == rep_bs)
            ]
            if sub.empty:
                ax.set_visible(False)
                continue

            xs: list[float] = []
            ys: list[float] = []
            for p_idx, pname in enumerate(policy_order):
                row_df = sub[sub["policy_name"] == pname]
                if row_df.empty:
                    continue
                row = row_df.iloc[0]
                risk_pct, ci_lo, ci_hi = _match_offline_disagreement(exp_f, model, prec, pname)
                if risk_pct is None:
                    risk_pct = float(row["online_residual_disagreement_rate"]) * 100.0
                    ci_lo = ci_hi = risk_pct
                tp = float(row["throughput_ips_mean"])
                tp_lo = max(0.0, tp - float(row["throughput_ips_ci95_low"]))
                tp_hi = max(0.0, float(row["throughput_ips_ci95_high"]) - tp)
                xerr_l = max(0.0, risk_pct - (ci_lo or risk_pct))
                xerr_h = max(0.0, (ci_hi or risk_pct) - risk_pct)

                ax.errorbar(
                    risk_pct,
                    tp,
                    xerr=[[xerr_l], [xerr_h]],
                    yerr=[[tp_lo], [tp_hi]],
                    fmt=SERIES_MARKERS[p_idx % len(SERIES_MARKERS)],
                    color=SERIES_COLORS[p_idx % len(SERIES_COLORS)],
                    markersize=7.5,
                    capsize=2.5,
                    elinewidth=1.1,
                    label=POLICY_SHORT_LABELS.get(pname, pname),
                    zorder=4,
                )
                xs.append(risk_pct)
                ys.append(tp)

            # Pareto frontier (minimize risk, maximize throughput)
            if len(xs) >= 2:
                order = np.argsort(xs)
                p_x: list[float] = []
                p_y: list[float] = []
                best_tp = -1.0
                for idx in order:
                    if ys[idx] > best_tp + 1e-6:
                        p_x.append(xs[idx])
                        p_y.append(ys[idx])
                        best_tp = ys[idx]
                ax.plot(p_x, p_y, linestyle="--", color="#111827", linewidth=1.4, zorder=3)

            if legend_handles is None:
                legend_handles, legend_labels = ax.get_legend_handles_labels()

            ax.set_xlim(left=-0.02)
            ax.set_ylim(bottom=0)
            ax.set_title(f"{MODEL_LABELS.get(model, model)} · {PRECISION_LABELS.get(prec, prec)}")
            if r_idx == len(precs) - 1:
                ax.set_xlabel("Held-Out Residual Top-1 Disagreement (%)  ← Lower Better")
            if c_idx == 0:
                ax.set_ylabel(f"Measured Throughput @ B={rep_bs} (img/s) ↑")

    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.96),
            ncol=min(6, len(legend_labels)),
            frameon=True,
            fontsize=8.5,
        )
    fig.suptitle(
        f"Risk–Throughput Pareto Frontier (Deployable Policies, B={rep_bs}; Error Bars: Wilson & Bootstrap 95% CI)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    return save_figure(fig, out_dir / "fig10_adaptive_risk_throughput_pareto")


def plot_fallback_vs_residual_disagreement(exp_f: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 11: Fallback Rate vs. Residual Disagreement (Deployable Signals + Oracle-Only Bound)."""
    ok = [r for r in exp_f.get("records", []) if r.get("status") == "ok"]
    if not ok:
        return []

    apply_publication_style()
    df = pd.DataFrame(ok)
    models = list(dict.fromkeys(df["model"].tolist()))
    precs = [p for p in ("bf16_amp", "fp16_amp") if p in set(df["low_precision"])]
    if not precs:
        precs = list(dict.fromkeys(df["low_precision"].tolist()))[:2]

    fig, axes = plt.subplots(
        len(precs),
        len(models),
        figsize=(5.3 * len(models), 4.0 * len(precs) + 0.6),
        squeeze=False,
    )

    legend_handles = None
    legend_labels = None

    for r_idx, prec in enumerate(precs):
        for c_idx, model in enumerate(models):
            ax = axes[r_idx, c_idx]
            sub = df[(df["model"] == model) & (df["low_precision"] == prec)]
            if sub.empty:
                ax.set_visible(False)
                continue

            # Policy C curve: fixed low-precision margin sweep + static low anchor at 0% fallback
            static_row = sub[sub["policy_name"] == "policy_b_static_low"]
            c_rows = sub[sub["policy_family"] == "Policy C: Fixed Margin Fallback"].sort_values("fallback_rate")
            curve = pd.concat([static_row, c_rows], ignore_index=True)
            if not curve.empty:
                x = curve["fallback_rate"].to_numpy() * 100.0
                y = curve["residual_disagreement_rate"].to_numpy() * 100.0
                yl = np.maximum(0.0, y - curve["residual_disagreement_wilson_low"].to_numpy() * 100.0)
                yh = np.maximum(0.0, curve["residual_disagreement_wilson_high"].to_numpy() * 100.0 - y)
                ax.errorbar(
                    x,
                    y,
                    yerr=[yl, yh],
                    color=SERIES_COLORS[0],
                    marker="o",
                    linewidth=2.0,
                    capsize=2.2,
                    label="Low-Prec Margin Sweep (Policy C)",
                )

            # Policy E: calibrated alternative signals
            alt_specs = [
                ("logit_gap", SERIES_COLORS[1], "s", "Logit Gap (Policy E)"),
                ("max_prob", SERIES_COLORS[2], "^", "Max Softmax Prob (Policy E)"),
                ("neg_entropy", SERIES_COLORS[3], "D", "Neg. Entropy (Policy E)"),
            ]
            for sig, col, mk, lbl in alt_specs:
                s_rows = sub[
                    (sub["policy_family"] == "Policy E: Alternative Signals")
                    & (sub["signal"] == sig)
                ].sort_values("fallback_rate")
                if not s_rows.empty:
                    ax.plot(
                        s_rows["fallback_rate"].to_numpy() * 100.0,
                        s_rows["residual_disagreement_rate"].to_numpy() * 100.0,
                        color=col,
                        marker=mk,
                        linestyle=":",
                        linewidth=1.5,
                        markersize=5.5,
                        label=lbl,
                    )

            # Oracle-only hindsight bound (dashed black, explicitly non-deployable)
            o_rows = sub[sub["oracle_only"] == True].sort_values("fallback_rate")  # noqa: E712
            if not o_rows.empty:
                o_curve = pd.concat([static_row, o_rows], ignore_index=True)
                ax.plot(
                    o_curve["fallback_rate"].to_numpy() * 100.0,
                    o_curve["residual_disagreement_rate"].to_numpy() * 100.0,
                    color="#111827",
                    linestyle="--",
                    marker="x",
                    linewidth=1.4,
                    label="Oracle FP32 Margin (Non-Deployable)",
                )

            if legend_handles is None:
                legend_handles, legend_labels = ax.get_legend_handles_labels()

            ax.set_xlim(left=-0.5)
            ax.set_ylim(bottom=-0.02)
            ax.set_title(f"{MODEL_LABELS.get(model, model)} · {PRECISION_LABELS.get(prec, prec)}")
            if r_idx == len(precs) - 1:
                ax.set_xlabel("Fallback Rate to FP32 (%)")
            if c_idx == 0:
                ax.set_ylabel("Residual Top-1 Disagreement (%)")

    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.96),
            ncol=3,
            frameon=True,
            fontsize=8.3,
        )
    fig.suptitle(
        "Held-Out Fallback Rate vs. Residual Disagreement (Error Bars: Wilson 95% CI)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    return save_figure(fig, out_dir / "fig11_fallback_vs_residual_disagreement")


def plot_threshold_vs_latency(exp_f: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 12: End-to-End Measured Latency vs. Analytical Linear Proxy Across Batch Sizes."""
    online = exp_f.get("online_systems_benchmark", [])
    if not online:
        return []

    apply_publication_style()
    df = pd.DataFrame(online)
    models = list(dict.fromkeys(df["model"].tolist()))
    primary_prec = _choose_primary_low_prec(df)

    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 4.6), squeeze=False)
    plot_policies = [
        ("fp32_only", "FP32 Reference", SERIES_COLORS[0], "o"),
        ("static_low", f"Static {PRECISION_LABELS.get(primary_prec, primary_prec)}", SERIES_COLORS[1], "s"),
        ("adaptive_margin_0.02", "Adaptive Margin τ=0.02", SERIES_COLORS[2], "^"),
        ("adaptive_margin_0.10", "Adaptive Margin τ=0.10", SERIES_COLORS[3], "D"),
        ("adaptive_calibrated_eps0.10pct", "Calibrated ε=0.10%", SERIES_COLORS[4], "v"),
    ]
    legend_handles = None
    legend_labels = None

    for c_idx, (ax, model) in enumerate(zip(axes[0], models, strict=True)):
        sub_m = df[(df["model"] == model) & (df["low_precision"] == primary_prec)]
        if sub_m.empty:
            continue
        batch_sizes = sorted(sub_m["batch_size"].unique())

        for pname, lbl, col, mk in plot_policies:
            sub_p = sub_m[sub_m["policy_name"] == pname].sort_values("batch_size")
            if sub_p.empty:
                continue
            x = sub_p["batch_size"].to_numpy()
            ns = sub_p["num_samples"].to_numpy(dtype=np.float64)
            y = sub_p["total_ms_mean"].to_numpy() / ns
            el = np.maximum(0.0, y - sub_p["total_ms_ci95_low"].to_numpy() / ns)
            eh = np.maximum(0.0, sub_p["total_ms_ci95_high"].to_numpy() / ns - y)
            ax.errorbar(
                x, y, yerr=[el, eh], color=col, marker=mk, linewidth=1.9, capsize=2.5, label=lbl
            )

        # Plot theoretical linear cost for τ=0.10 to expose real micro-batch overhead gap!
        sub_t10 = sub_m[sub_m["policy_name"] == "adaptive_margin_0.10"].sort_values("batch_size")
        if not sub_t10.empty:
            ns10 = sub_t10["num_samples"].to_numpy(dtype=np.float64)
            ax.plot(
                sub_t10["batch_size"].to_numpy(),
                sub_t10["theoretical_linear_cost_ms"].to_numpy() / ns10,
                color="#111827",
                linestyle="--",
                linewidth=1.5,
                label="Analytical Linear Proxy (τ=0.10)",
            )

        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

        ax.set_xscale("log", base=2)
        ax.set_xticks(batch_sizes)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Batch Size (log₂ scale)")
        if c_idx == 0:
            ax.set_ylabel("Amortized End-to-End Latency (ms / image)")
        ax.set_title(f"{MODEL_LABELS.get(model, model)} ({PRECISION_LABELS.get(primary_prec, primary_prec)})")

    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=3,
            frameon=True,
            fontsize=8.3,
        )
    fig.suptitle(
        "Real Measured Adaptive Latency vs. Analytical Linear Proxy Across Batch Sizes (K=10 Trials)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    return save_figure(fig, out_dir / "fig12_threshold_vs_latency")


def plot_policy_comparison_architectures(exp_f: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 13: Precision Policy Comparison Across Architectures (Speedup & Reliability)."""
    online = exp_f.get("online_systems_benchmark", [])
    if not online:
        return []

    apply_publication_style()
    df = pd.DataFrame(online)
    models = list(dict.fromkeys(df["model"].tolist()))
    rep_bs = _pick_representative_batch_size(df)
    primary_prec = _choose_primary_low_prec(df)

    compare_policies = [
        ("static_low", "Static Low"),
        ("adaptive_margin_0.02", "Margin τ=0.02"),
        ("adaptive_margin_0.10", "Margin τ=0.10"),
        ("adaptive_calibrated_eps0.10pct", "Calib. ε=0.1%"),
        ("adaptive_logit_gap_eps0.10pct", "LogitGap ε=0.1%"),
    ]

    fig, (ax_sp, ax_risk) = plt.subplots(1, 2, figsize=(13.2, 4.7))
    x = np.arange(len(models))
    w = 0.78 / len(compare_policies)

    max_sp = 1.2
    max_risk = 0.25

    for p_idx, (pname, plbl) in enumerate(compare_policies):
        sp_vals: list[float] = []
        risk_vals: list[float] = []
        risk_el: list[float] = []
        risk_eh: list[float] = []
        for model in models:
            sub = df[
                (df["model"] == model)
                & (df["low_precision"] == primary_prec)
                & (df["batch_size"] == rep_bs)
                & (df["policy_name"] == pname)
            ]
            sp = float(sub["speedup_vs_fp32"].iloc[0]) if not sub.empty else 0.0
            sp_vals.append(sp)
            max_sp = max(max_sp, sp)

            r_pct, r_lo, r_hi = _match_offline_disagreement(exp_f, model, primary_prec, pname)
            rv = r_pct if r_pct is not None else 0.0
            risk_vals.append(rv)
            risk_el.append(max(0.0, rv - (r_lo if r_lo is not None else rv)))
            risk_eh.append(max(0.0, (r_hi if r_hi is not None else rv) - rv))
            max_risk = max(max_risk, (r_hi if r_hi is not None else rv))

        offset = (p_idx - (len(compare_policies) - 1) / 2.0) * w
        col = SERIES_COLORS[p_idx % len(SERIES_COLORS)]
        bars_sp = ax_sp.bar(
            x + offset, sp_vals, width=w * 0.88, color=col, edgecolor="#1F2937", linewidth=0.5, label=plbl
        )
        for b, val in zip(bars_sp, sp_vals, strict=True):
            if val > 0:
                ax_sp.text(
                    b.get_x() + b.get_width() / 2.0,
                    val + max_sp * 0.02,
                    f"{val:.2f}×",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                )

        ax_risk.bar(
            x + offset,
            risk_vals,
            yerr=[risk_el, risk_eh],
            capsize=2.0,
            width=w * 0.88,
            color=col,
            edgecolor="#1F2937",
            linewidth=0.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#374151"},
            label=plbl,
        )

    ax_sp.axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0)
    ax_sp.set_xticks(x)
    ax_sp.set_xticklabels([MODEL_LABELS.get(m, m) for m in models])
    ax_sp.set_ylim(0, max_sp * 1.20)
    ax_sp.set_ylabel(f"Real Measured Speedup vs. FP32 @ B={rep_bs} (×)")
    ax_sp.set_title(f"End-to-End Speedup ({PRECISION_LABELS.get(primary_prec, primary_prec)})")

    ax_risk.set_xticks(x)
    ax_risk.set_xticklabels([MODEL_LABELS.get(m, m) for m in models])
    ax_risk.set_ylim(0, max_risk * 1.22)
    ax_risk.set_ylabel("Held-Out Residual Top-1 Disagreement (%)")
    ax_risk.set_title("Reliability vs. Strict FP32 (Wilson 95% CI)")

    handles, labels = ax_sp.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(compare_policies),
        frameon=True,
        fontsize=8.5,
    )
    fig.suptitle(
        "Architecture Comparison: Real Systems Speedup vs. Held-Out Disagreement Reduction",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    return save_figure(fig, out_dir / "fig13_policy_comparison_architectures")


def plot_adaptive_runtime_overhead(exp_f: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 14: Stage-by-Stage Runtime Overhead Breakdown of Online Adaptive Execution."""
    online = exp_f.get("online_systems_benchmark", [])
    if not online:
        return []

    apply_publication_style()
    df = pd.DataFrame(online)
    models = list(dict.fromkeys(df["model"].tolist()))
    primary_prec = _choose_primary_low_prec(df)
    rep_bs = _pick_representative_batch_size(df)

    sub = df[
        (df["low_precision"] == primary_prec)
        & (df["batch_size"] == rep_bs)
        & (df["policy_name"].isin(["static_low", "adaptive_margin_0.10", "adaptive_calibrated_eps0.10pct", "fp32_only"]))
    ]
    if sub.empty:
        return []

    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.6), squeeze=False)
    order = ["fp32_only", "static_low", "adaptive_margin_0.10", "adaptive_calibrated_eps0.10pct"]
    short = ["FP32\nRef", "Static\nLow", "Margin\nτ=0.10", "Calib.\nε=0.1%"]
    stages = [
        ("low_precision_ms", "Low-Prec Forward", PALETTE["blue"]),
        ("confidence_ms", "Confidence Score", PALETTE["sky"]),
        ("select_gather_ms", "Select & Gather", PALETTE["amber"]),
        ("fp32_fallback_ms", "FP32 Fallback", PALETTE["orange"]),
        ("scatter_ms", "Output Scatter", PALETTE["purple"]),
    ]

    legend_handles = None
    legend_labels = None

    for c_idx, (ax, model) in enumerate(zip(axes[0], models, strict=True)):
        sub_m = sub[sub["model"] == model]
        present = [p for p in order if p in set(sub_m["policy_name"])]
        x = np.arange(len(present))
        bottom = np.zeros(len(present), dtype=np.float64)

        for key, lbl, col in stages:
            vals = np.array(
                [
                    float(sub_m[sub_m["policy_name"] == p].iloc[0]["stage_breakdown_ms"].get(key, 0.0))
                    for p in present
                ],
                dtype=np.float64,
            )
            ax.bar(x, vals, bottom=bottom, width=0.56, label=lbl, color=col, edgecolor="#1F2937", linewidth=0.5)
            bottom += vals

        for i, tot in enumerate(bottom):
            fb = float(sub_m[sub_m["policy_name"] == present[i]].iloc[0]["fallback_rate"]) * 100.0
            note = f"{tot:.1f} ms" if present[i] in {"fp32_only", "static_low"} else f"{tot:.1f} ms\n(fb={fb:.1f}%)"
            ax.text(i, tot + max(bottom) * 0.02, note, ha="center", va="bottom", fontsize=7.6)

        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

        ax.set_xticks(x)
        ax.set_xticklabels([short[order.index(p)] for p in present])
        ax.set_ylim(0, max(bottom) * 1.24 if len(bottom) else 1.0)
        if c_idx == 0:
            ax.set_ylabel(f"Stage-Instrumented Pass Latency @ B={rep_bs} (ms)")
        ax.set_title(f"{MODEL_LABELS.get(model, model)} ({PRECISION_LABELS.get(primary_prec, primary_prec)})")

    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=len(stages),
            frameon=True,
            fontsize=8.2,
        )
    fig.suptitle(
        f"Online Adaptive Precision Runtime Overhead Breakdown (B={rep_bs}, Real Held-Out Images)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    return save_figure(fig, out_dir / "fig14_adaptive_runtime_overhead")


def plot_region_workload_scaling(exp_f2: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 15: Experiment F2 Shared-Image + Batched Focal-Crop Multi-Region Scaling (COCO 2017)."""
    recs = exp_f2.get("records", [])
    if len(recs) < 2:
        return []

    apply_publication_style()
    pretty = {
        "A_sequential_fp32": "A: Seq\nFP32",
        "B_shared_fp32_cb1": "B: Shared\nFP32 B=1",
        "C_shared_fp32_cb4": "C: Shared\nFP32 B=4",
        "C_shared_fp32_cb8": "C: Shared\nFP32 B=8",
        "C_shared_fp32_cb16": "C: Shared\nFP32 B=16",
        "D_shared_fp16_amp_cb16": "D: Shared\nFP16 B=16",
        "E_adaptive_view_fp16_cb16": "E: Adaptive\nFP16 B=16",
    }
    labels = [pretty.get(r["config_label"], r["config_label"]) for r in recs]
    x = np.arange(len(recs))

    fig, (ax_lat, ax_tp) = plt.subplots(1, 2, figsize=(13.6, 4.8))

    full_ms = np.array([r["full_image_encode_ms_mean"] for r in recs], dtype=np.float64)
    crop_ms = np.array([r["focal_crop_encode_ms_mean"] for r in recs], dtype=np.float64)
    fuse_ms = np.array([r["fusion_and_pool_ms_mean"] for r in recs], dtype=np.float64)
    fb_ms = np.array([r["fallback_ms_mean"] for r in recs], dtype=np.float64)
    tot_ms = np.array([r["total_ms_mean"] for r in recs], dtype=np.float64)

    ax_lat.bar(x, full_ms, width=0.58, label="Full-Image ViT Encode", color=PALETTE["blue"], edgecolor="#1F2937", linewidth=0.5)
    ax_lat.bar(x, crop_ms, bottom=full_ms, width=0.58, label="Focal-Crop ViT Encode", color=PALETTE["orange"], edgecolor="#1F2937", linewidth=0.5)
    ax_lat.bar(x, fuse_ms, bottom=full_ms + crop_ms, width=0.58, label="RoI Pool & Fusion", color=PALETTE["green"], edgecolor="#1F2937", linewidth=0.5)
    if np.any(fb_ms > 0.05):
        ax_lat.bar(
            x, fb_ms, bottom=full_ms + crop_ms + fuse_ms, width=0.58, label="Adaptive FP32 Fallback", color=PALETTE["purple"], edgecolor="#1F2937", linewidth=0.5
        )
    for i, t in enumerate(tot_ms):
        ax_lat.text(i, t + max(tot_ms) * 0.02, f"{t / 1000.0:.2f}s", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(labels, fontsize=8.0)
    ax_lat.set_ylim(0, max(tot_ms) * 1.22)
    ax_lat.set_ylabel("Total End-to-End Latency (ms)")
    ax_lat.set_title("Stage Latency Breakdown")
    ax_lat.legend(loc="upper right", fontsize=8.0)

    rps = np.array([r["regions_per_sec_mean"] for r in recs], dtype=np.float64)
    rps_el = np.maximum(0.0, rps - np.array([r["regions_per_sec_ci95_low"] for r in recs], dtype=np.float64))
    rps_eh = np.maximum(0.0, np.array([r["regions_per_sec_ci95_high"] for r in recs], dtype=np.float64) - rps)
    sp = [r["speedup_vs_sequential"] for r in recs]

    bars = ax_tp.bar(
        x,
        rps,
        yerr=[rps_el, rps_eh],
        capsize=2.5,
        width=0.58,
        color=[SERIES_COLORS[min(i, len(SERIES_COLORS) - 1)] for i in range(len(recs))],
        edgecolor="#1F2937",
        linewidth=0.5,
        error_kw={"elinewidth": 1.0, "ecolor": "#374151"},
    )
    for b, val, eh, s in zip(bars, rps, rps_eh, sp, strict=True):
        ax_tp.text(
            b.get_x() + b.get_width() / 2.0,
            val + eh + max(rps) * 0.025,
            f"{val:.0f}\n({s:.2f}×)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    ax_tp.set_xticks(x)
    ax_tp.set_xticklabels(labels, fontsize=8.0)
    ax_tp.set_ylim(0, max(rps) * 1.28)
    ax_tp.set_ylabel("Throughput (regions / sec)")
    ax_tp.set_title("End-to-End Throughput & Speedup (Bootstrap 95% CI)")

    bsum = exp_f2.get("box_count_summary", {})
    fig.suptitle(
        f"Experiment F2: Shared-Image + Batched Focal-Crop ViT-B/16 Scaling "
        f"({bsum.get('num_images', '?')} COCO 2017 Images, {bsum.get('total_regions', '?')} GT Regions)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "fig15_region_workload_scaling")
