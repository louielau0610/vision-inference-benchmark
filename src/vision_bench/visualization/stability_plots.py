"""Publication-grade figures (Figures 16-20) for Experiment G: GPU Telemetry & FP32 Baseline Stability."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from vision_bench.visualization.style import (
    PALETTE,
    SERIES_COLORS,
    SERIES_MARKERS,
    apply_publication_style,
    save_figure,
)

CONDITION_SHORT: dict[str, str] = {
    "G0_standalone_fp32": "G0: Standalone\nFP32",
    "G1_amp_fp16_context": "G1: FP16 AMP\nContext",
    "G1_amp_bf16_context": "G1: BF16 AMP\nContext",
    "G2_cast_fp16_context": "G2: FP16 Cast\nContext",
    "G2_cast_bf16_context": "G2: BF16 Cast\nContext",
    "G3_residency_cast_copy": "G3: Cast Copy\nResident",
    "G3_residency_inert_tensor": "G3: Inert VRAM\nResident",
}

TIMING_SHORT: dict[str, str] = {
    "T1_per_batch_sync": "T1: Per-Batch\nCUDA Sync",
    "T1_per_batch_sync_empty_cache": "T1 + empty_cache\n(Exp F Legacy)",
    "T2_whole_pass_cuda_event": "T2: Whole-Pass\nCUDA Event",
    "T3_sync_wall_clock": "T3: Synced\nWall-Clock",
    "H2D_end_to_end_T2": "H2D + Compute\nEnd-to-End",
}


def plot_fp32_baseline_contexts(
    exp_g: dict[str, Any],
    out_dir: Path,
    historical_fp32: dict[str, list[float]] | None = None,
) -> list[Path]:
    """Figure 16: FP32 Baseline Latency Across Precision Contexts (raw observations + 95% CIs)."""
    pa = exp_g.get("primary_analysis", {})
    cond_sums = pa.get("condition_summaries", {})
    sessions = exp_g.get("primary_sessions", [])
    if not cond_sums or not sessions:
        return []

    apply_publication_style()
    all_trials = [tr for s in sessions for tr in s.get("trials", [])]
    cond_order = [c for c in CONDITION_SHORT if c in cond_sums] + [
        c for c in sorted(cond_sums) if c not in CONDITION_SHORT
    ]

    has_hist = bool(historical_fp32)
    ncols = 2 if has_hist else 1
    widths = [1.0, 1.8] if has_hist else [1.0]
    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(12.2 if has_hist else 8.4, 4.8),
        gridspec_kw={"width_ratios": widths},
        sharey=True,
        squeeze=False,
    )
    rng = np.random.default_rng(42)

    all_y = [float(tr["latency_ms"]) for tr in all_trials]
    if has_hist and historical_fp32 is not None:
        all_y.extend(float(v) for vs in historical_fp32.values() for v in vs)
    y_top = max(all_y) * 1.18 if all_y else 1.0

    if has_hist and historical_fp32 is not None:
        ax_h = axes[0, 0]
        h_keys = list(historical_fp32.keys())
        for idx, hk in enumerate(h_keys):
            vals = np.asarray(historical_fp32[hk], dtype=np.float64)
            jitter = rng.uniform(-0.14, 0.14, size=vals.size)
            color = PALETTE["orange"] if "amp" in hk.lower() else PALETTE["green"]
            ax_h.scatter(idx + jitter, vals, alpha=0.55, s=24, color=color, zorder=3)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            ax_h.errorbar(
                [idx],
                [mean_v],
                yerr=[1.96 * std_v / max(1.0, np.sqrt(vals.size))],
                fmt="D",
                color="#111827",
                markersize=6,
                capsize=4,
                linewidth=1.8,
                zorder=5,
            )
            ax_h.text(
                idx,
                mean_v + max(y_top * 0.015, std_v * 0.4),
                f"{mean_v:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )
        ax_h.set_xticks(range(len(h_keys)))
        ax_h.set_xticklabels([k.replace("_", "\n") for k in h_keys], fontsize=8.5)
        ax_h.set_ylabel("Strict FP32 Total Pass Latency (ms, n=250)")
        ax_h.set_title("Historical Exp F (Fixed Order)\nUncontrolled Device State")

    ax_c = axes[0, 1 if has_hist else 0]
    for idx, cond in enumerate(cond_order):
        vals = np.array([float(tr["latency_ms"]) for tr in all_trials if tr.get("condition") == cond], dtype=np.float64)
        summ = cond_sums[cond]
        color = SERIES_COLORS[idx % len(SERIES_COLORS)]
        jitter = rng.uniform(-0.16, 0.16, size=vals.size)
        ax_c.scatter(idx + jitter, vals, alpha=0.45, s=22, color=color, zorder=3)
        mean_v = float(summ["mean"])
        lo = summ.get("ci95_low")
        hi = summ.get("ci95_high")
        if lo is not None and hi is not None:
            yerr = [[max(0.0, mean_v - float(lo))], [max(0.0, float(hi) - mean_v)]]
            ax_c.errorbar(
                [idx],
                [mean_v],
                yerr=yerr,
                fmt="o",
                color="#111827",
                markersize=6,
                capsize=4,
                linewidth=1.8,
                zorder=5,
            )
        else:
            ax_c.scatter([idx], [mean_v], color="#111827", s=36, zorder=5)
        ax_c.text(
            idx,
            mean_v + max(y_top * 0.018, float(summ["std"]) * 0.6),
            f"{mean_v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    ax_c.set_xticks(range(len(cond_order)))
    ax_c.set_xticklabels([CONDITION_SHORT.get(c, c) for c in cond_order], fontsize=8.3)
    if not has_hist:
        ax_c.set_ylabel("Strict FP32 Total Pass Latency (ms, n=250)")
    ax_c.set_title(
        f"Controlled Experiment G ({exp_g.get('primary_model', 'vit_b_16')}, B={exp_g.get('primary_batch_size', 32)})\n"
        f"Balanced Randomized Blocks ({pa.get('num_sessions', 1)} Sessions, Mean ± 95% Bootstrap CI)"
    )
    ax_c.set_ylim(0, y_top)

    fig.suptitle(
        "Strict FP32 Baseline Latency Across Precision Contexts (TF32 Disabled)",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return save_figure(fig, out_dir / "fig16_fp32_baseline_contexts")


def plot_gpu_telemetry_timeline(
    exp_g: dict[str, Any],
    telemetry_bundle: dict[str, Any] | None,
    out_dir: Path,
) -> list[Path]:
    """Figure 17: GPU SM Clock, Power Draw, Temperature, and Trial Latency on an Aligned Time Axis."""
    if not telemetry_bundle:
        return []
    prim_tel = telemetry_bundle.get("primary_sessions", [])
    prim_sess = exp_g.get("primary_sessions", [])
    if not prim_tel or not prim_sess:
        return []

    # Plot session 0 (the representative primary session with dense telemetry)
    samples = prim_tel[0].get("samples", [])
    trials = prim_sess[0].get("trials", [])
    if len(samples) < 2 or not trials:
        return []

    t0 = float(samples[0]["monotonic_ts"])
    t_s = np.array([float(s["monotonic_ts"]) - t0 for s in samples], dtype=np.float64)
    clk = np.array([np.nan if s.get("sm_clock_mhz") is None else float(s["sm_clock_mhz"]) for s in samples])
    pwr = np.array([np.nan if s.get("power_draw_w") is None else float(s["power_draw_w"]) for s in samples])
    tmp = np.array([np.nan if s.get("temperature_c") is None else float(s["temperature_c"]) for s in samples])

    if np.all(np.isnan(clk)) and np.all(np.isnan(pwr)) and np.all(np.isnan(tmp)):
        return []

    apply_publication_style()
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 8.2), sharex=True)

    # Panel 1: SM Clock
    axes[0].plot(t_s, clk, color=PALETTE["blue"], linewidth=1.4)
    axes[0].set_ylabel("SM Clock\n(MHz)")
    axes[0].set_ylim(bottom=0)
    axes[0].set_title(
        f"Aligned GPU Telemetry & Trial Latency Timeline — {prim_sess[0].get('session_id', 'session_0')} "
        f"({exp_g.get('primary_model', 'vit_b_16')}, B={exp_g.get('primary_batch_size', 32)})"
    )

    # Panel 2: Power Draw
    axes[1].plot(t_s, pwr, color=PALETTE["orange"], linewidth=1.4)
    axes[1].set_ylabel("Power Draw\n(W)")
    axes[1].set_ylim(bottom=0)

    # Panel 3: Temperature
    axes[2].plot(t_s, tmp, color=PALETTE["purple"], linewidth=1.4)
    axes[2].set_ylabel("GPU Temp\n(°C)")
    axes[2].set_ylim(bottom=0)

    # Panel 4: Trial Latencies colored by condition
    conds = sorted({str(tr["condition"]) for tr in trials})
    cmap = {c: SERIES_COLORS[i % len(SERIES_COLORS)] for i, c in enumerate(conds)}
    for cond in conds:
        sub = [tr for tr in trials if str(tr["condition"]) == cond]
        x_mid = [0.5 * (float(tr["start_mono"]) + float(tr["end_mono"])) - t0 for tr in sub]
        y_ms = [float(tr["latency_ms"]) for tr in sub]
        axes[3].scatter(
            x_mid,
            y_ms,
            label=CONDITION_SHORT.get(cond, cond).replace("\n", " "),
            color=cmap[cond],
            s=28,
            alpha=0.85,
        )
    axes[3].set_ylabel("Pass Latency\n(ms)")
    axes[3].set_xlabel("Elapsed Session Time (seconds, monotonic-clock aligned)")
    y_max_lat = max((float(tr["latency_ms"]) for tr in trials), default=100.0)
    axes[3].set_ylim(0, y_max_lat * 1.18)
    axes[3].legend(loc="lower right", ncol=2, fontsize=7.5, framealpha=0.92)

    # Mark warmup-to-timed transition and trial block boundaries lightly across all 4 panels
    first_timed_t = min(float(tr["start_mono"]) - t0 for tr in trials)
    x_span = max(float(t_s[-1] - t_s[0]), 1e-3)
    for ax in axes:
        ax.axvline(first_timed_t, color=PALETTE["charcoal"], linestyle="--", linewidth=1.0, alpha=0.75)
    axes[0].text(
        first_timed_t + 0.01 * x_span,
        axes[0].get_ylim()[1] * 0.94,
        "Timed Randomized Blocks →",
        fontsize=7.8,
        color=PALETTE["charcoal"],
        va="top",
    )

    block_starts = sorted(
        {
            min(float(tr["start_mono"]) - t0 for tr in trials if tr["trial_index"] == ti)
            for ti in {tr["trial_index"] for tr in trials}
        }
    )
    for b_t in block_starts:
        for ax in axes:
            ax.axvline(b_t, color="#9CA3AF", linestyle=":", linewidth=0.7, alpha=0.6)

    fig.tight_layout()
    return save_figure(fig, out_dir / "fig17_gpu_telemetry_timeline")


def plot_order_and_cross_session(exp_g: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 18: Cross-Session Stability and Execution-Position Drift Analysis."""
    sessions = exp_g.get("primary_sessions", [])
    if not sessions:
        return []

    apply_publication_style()
    fig, (ax_sess, ax_pos) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    all_trials = [tr for s in sessions for tr in s.get("trials", [])]
    conds = [c for c in CONDITION_SHORT if any(tr["condition"] == c for tr in all_trials)]
    sess_ids = [s["session_id"] for s in sessions]

    # Left panel: Per-session means with ±std bars
    x_s = np.arange(len(sess_ids))
    width = 0.78 / max(1, len(conds))
    for i, cond in enumerate(conds):
        means: list[float] = []
        stds: list[float] = []
        for sid in sess_ids:
            vals = [float(tr["latency_ms"]) for tr in all_trials if tr["session_id"] == sid and tr["condition"] == cond]
            means.append(float(np.mean(vals)) if vals else 0.0)
            stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        offset = (i - (len(conds) - 1) / 2.0) * width
        ax_sess.bar(
            x_s + offset,
            means,
            width=width,
            yerr=stds,
            capsize=2.5,
            label=CONDITION_SHORT.get(cond, cond).replace("\n", " "),
            color=SERIES_COLORS[i % len(SERIES_COLORS)],
            edgecolor="#1F2937",
            linewidth=0.5,
        )
    ax_sess.set_xticks(x_s)
    ax_sess.set_xticklabels(sess_ids)
    ax_sess.set_ylim(bottom=0)
    ax_sess.set_ylabel("Mean Pass Latency ± SD (ms)")
    ax_sess.set_title("Cross-Session Stability (Independent Processes)")
    ax_sess.legend(loc="lower right", fontsize=7.2, ncol=2)

    # Right panel: Latency vs. execution position within each session
    for s_idx, sess in enumerate(sessions):
        tr_list = sorted(sess.get("trials", []), key=lambda r: int(r["execution_position"]))
        pos = [int(r["execution_position"]) for r in tr_list]
        lat = [float(r["latency_ms"]) for r in tr_list]
        ax_pos.plot(
            pos,
            lat,
            marker=SERIES_MARKERS[s_idx % len(SERIES_MARKERS)],
            color=SERIES_COLORS[s_idx % len(SERIES_COLORS)],
            linewidth=1.3,
            markersize=4.5,
            alpha=0.85,
            label=sess["session_id"],
        )
    oe = exp_g.get("primary_analysis", {}).get("execution_order_effect", {})
    rho = oe.get("position_spearman_rho")
    pval = oe.get("position_spearman_p")
    subtitle = f"Spearman ρ={rho:.3f}, p={pval:.3g}" if rho is not None and pval is not None else "Order trajectory"
    ax_pos.set_xlabel("Execution Position Within Session")
    ax_pos.set_ylabel("Pass Latency (ms)")
    ax_pos.set_ylim(bottom=0)
    ax_pos.set_title(f"Execution-Order Effect ({subtitle})")
    ax_pos.legend(loc="best", fontsize=8.0)

    fig.suptitle(
        f"Cross-Session Reproducibility & Execution-Order Stability ({exp_g.get('primary_model', 'vit_b_16')}, B={exp_g.get('primary_batch_size', 32)})",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "fig18_order_and_cross_session")


def plot_timing_methodology_comparison(exp_g: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 19: CUDA Event (T1, T1+empty_cache, T2) vs. Synchronized Wall-Clock (T3) & H2D E2E."""
    tm = exp_g.get("timing_methodology")
    if not tm or not tm.get("method_summaries"):
        return []

    msums = tm["method_summaries"]
    trials = tm.get("trials", [])
    order = [k for k in TIMING_SHORT if k in msums]
    if len(order) < 2:
        return []

    apply_publication_style()
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    rng = np.random.default_rng(42)

    means = [float(msums[k]["pass_latency"]["mean"]) for k in order]
    lo_err = [
        max(0.0, float(msums[k]["pass_latency"]["mean"]) - float(msums[k]["pass_latency"]["ci95_low"]))
        if msums[k]["pass_latency"].get("ci95_low") is not None
        else 0.0
        for k in order
    ]
    hi_err = [
        max(0.0, float(msums[k]["pass_latency"]["ci95_high"]) - float(msums[k]["pass_latency"]["mean"]))
        if msums[k]["pass_latency"].get("ci95_high") is not None
        else 0.0
        for k in order
    ]

    x = np.arange(len(order))
    colors = [SERIES_COLORS[i % len(SERIES_COLORS)] for i in range(len(order))]
    ax.bar(
        x,
        means,
        width=0.56,
        yerr=[lo_err, hi_err],
        capsize=4,
        color=colors,
        alpha=0.82,
        edgecolor="#1F2937",
        linewidth=0.7,
        zorder=2,
    )
    all_pts = [float(tr["latency_ms"]) for tr in trials if tr.get("method_label") in set(order)]
    ci_tops = [m + h for m, h in zip(means, hi_err, strict=True)]
    y_ceil = max([*ci_tops, *all_pts, 1.0]) * 1.16

    for i, key in enumerate(order):
        pts = [float(tr["latency_ms"]) for tr in trials if tr.get("method_label") == key]
        if pts:
            jitter = rng.uniform(-0.14, 0.14, size=len(pts))
            ax.scatter(i + jitter, pts, color="#111827", s=20, alpha=0.70, zorder=4)
        ax.text(
            i,
            means[i] + hi_err[i] + y_ceil * 0.018,
            f"{means[i]:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([TIMING_SHORT[k] for k in order], fontsize=8.8)
    ax.set_ylim(0, y_ceil)
    ax.set_ylabel("Strict FP32 Total Pass Latency (ms, n=250)")
    ax.set_title(
        f"Timing Methodology Comparison: Per-Batch Sync vs. Whole-Pass CUDA Event vs. Wall-Clock\n"
        f"({exp_g.get('primary_model', 'vit_b_16')}, B={exp_g.get('primary_batch_size', 32)}; Bars: Mean ± 95% Bootstrap CI, Dots: Raw Trials)"
    )
    fig.tight_layout()
    return save_figure(fig, out_dir / "fig19_timing_methodology_comparison")


def plot_adaptive_controlled_reeval(exp_g: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 20: Controlled Re-evaluation of Strict FP32 vs. Static BF16 AMP vs. Adaptive BF16 AMP (τ=0.02).

    Refuses to plot any model entry whose cross-session comparability failed or whose pooled
    estimates were suppressed (`comparability_valid=False`, `policy_summaries=None`, or failed audit).
    """
    from vision_bench.metrics.stability import audit_historical_adaptive_reevaluation

    reeval = exp_g.get("adaptive_reevaluation", {})
    if not reeval:
        return []

    models = [
        mname
        for mname, entry in reeval.items()
        if isinstance(entry, dict)
        and entry.get("comparability_valid") is not False
        and entry.get("pooled_estimates_status") != "suppressed_non_comparable"
        and isinstance(entry.get("policy_summaries"), dict)
        and audit_historical_adaptive_reevaluation(entry).get("status") != "FAIL"
    ]
    if not models:
        return []

    apply_publication_style()
    fig, axes = plt.subplots(1, len(models), figsize=(5.8 * len(models), 4.7), squeeze=False)

    for ax, mname in zip(axes[0], models, strict=True):
        entry = reeval[mname]
        lp = entry["low_precision"]
        tau = entry["margin_threshold"]
        pol_keys = [
            "strict_fp32",
            f"static_{lp}",
            f"adaptive_{lp}_margin_{tau:g}",
        ]
        lp_disp = lp.replace("_", " ").upper()
        pol_labels = [
            "Strict FP32\n(TF32=False)",
            f"Static\n{lp_disp}",
            f"Adaptive {lp_disp}\n(margin τ={tau:g})",
        ]
        pretty_model = {"vit_b_16": "ViT-B/16", "resnet50": "ResNet-50"}.get(mname, mname)
        psums = entry["policy_summaries"]
        rel250 = entry["reliability_250"]
        means = [float(psums[k]["mean"]) for k in pol_keys]
        lo_e = [
            max(0.0, float(psums[k]["mean"]) - float(psums[k]["ci95_low"]))
            if psums[k].get("ci95_low") is not None
            else 0.0
            for k in pol_keys
        ]
        hi_e = [
            max(0.0, float(psums[k]["ci95_high"]) - float(psums[k]["mean"]))
            if psums[k].get("ci95_high") is not None
            else 0.0
            for k in pol_keys
        ]

        x = np.arange(3)
        bar_cols = [PALETTE["gray"], PALETTE["blue"], PALETTE["green"]]
        ax.bar(
            x,
            means,
            width=0.52,
            yerr=[lo_e, hi_e],
            capsize=4,
            color=bar_cols,
            edgecolor="#1F2937",
            linewidth=0.7,
        )
        fp32_m = means[0]
        for i, (pk, mv) in enumerate(zip(pol_keys, means, strict=True)):
            sp = (fp32_m / mv) if mv > 0 else 1.0
            rinfo = rel250.get(pk, {})
            flips = int(rinfo.get("residual_top1_flips_vs_fp32", 0))
            flip_word = "flip" if flips == 1 else "flips"
            fb_pct = float(rinfo.get("fallback_rate", 0.0)) * 100.0
            note = f"{mv:.1f} ms\n({sp:.2f}×)"
            if i == 1:
                note += f"\n{flips} {flip_word}/250"
            elif i == 2:
                note += f"\nFB {fb_pct:.1f}%, {flips} {flip_word}"
            ax.text(i, mv + hi_e[i] + max(means) * 0.025, note, ha="center", va="bottom", fontsize=8.1, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(pol_labels, fontsize=8.8)
        ax.set_ylim(0, max(means) * 1.28)
        ax.set_ylabel("Matched Pass Latency (ms, n=250)")
        ax.set_title(f"{pretty_model} (B={entry['batch_size']}, {entry['num_sessions']} Sessions)")

    fig.suptitle(
        "Controlled Re-evaluation of Adaptive Precision Under Verified FP32 Baselines",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return save_figure(fig, out_dir / "fig20_adaptive_controlled_reeval")


RESIDENCY_SHORT: dict[str, str] = {
    "R0_standalone_fp32": "R0: Standalone\nFP32",
    "R1_fp32_plus_fp16_model_copy": "R1: FP32 +\nFP16 Copy",
    "R2_fp32_plus_inert_tensor": "R2: FP32 +\nInert Tensor",
    "R3_cast_fp16_engine_context": "R3: FP16 Cast\nEngine Context",
}


def plot_isolated_residency_ablation(exp_g6: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 21: Experiment G6 — Isolated-Process GPU Memory Residency Ablation (VRAM & Latency)."""
    proc_sums = exp_g6.get("process_level_summaries", {})
    mem_sums = exp_g6.get("memory_lifecycle_summary", {})
    if not proc_sums:
        return []

    conds = [c for c in RESIDENCY_SHORT if c in proc_sums] + [
        c for c in sorted(proc_sums) if c not in RESIDENCY_SHORT
    ]
    if not conds:
        return []

    apply_publication_style()
    fig, (ax_mem, ax_lat) = plt.subplots(1, 2, figsize=(11.6, 4.7))
    x = np.arange(len(conds))
    labels = [RESIDENCY_SHORT.get(c, c) for c in conds]

    # Left panel: Peak Allocated vs. Reserved vs. Post-Residency Allocated Memory (MiB)
    alloc_after_res = [
        float(mem_sums.get(c, {}).get("after_extra_residency_allocated_mb_mean", 0.0)) for c in conds
    ]
    peak_alloc = [
        float(mem_sums.get(c, {}).get("during_timed_peak_allocated_mb_mean", 0.0)) for c in conds
    ]
    peak_res = [
        float(mem_sums.get(c, {}).get("during_timed_peak_reserved_mb_mean", 0.0)) for c in conds
    ]
    w = 0.26
    ax_mem.bar(x - w, alloc_after_res, width=w, label="Allocated (Post-Residency)", color=PALETTE["blue"], edgecolor="#1F2937", linewidth=0.5)
    ax_mem.bar(x, peak_alloc, width=w, label="Peak Allocated (Timed)", color=PALETTE["green"], edgecolor="#1F2937", linewidth=0.5)
    ax_mem.bar(x + w, peak_res, width=w, label="Peak Reserved (Timed)", color=PALETTE["orange"], edgecolor="#1F2937", linewidth=0.5)
    for i in range(len(conds)):
        ax_mem.text(i, peak_alloc[i] + max(peak_res + [1.0]) * 0.02, f"{peak_alloc[i]:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_mem.set_xticks(x)
    ax_mem.set_xticklabels(labels, fontsize=8.4)
    ax_mem.set_ylim(0, max(peak_res + peak_alloc + [1.0]) * 1.22)
    ax_mem.set_ylabel("PyTorch CUDA Memory (MiB)")
    ax_mem.set_title("Isolated-Process VRAM Footprint\n(Zero Co-Resident Sibling Conditions)")
    ax_mem.legend(loc="upper left", fontsize=7.6)

    # Right panel: Process-Mean Pass Latency (independent process units, per-block points overlaid)
    means = [float(proc_sums[c]["process_mean_ms"]) for c in conds]
    stds = [float(proc_sums[c]["between_process_std_ms"]) for c in conds]
    ax_lat.bar(
        x,
        means,
        width=0.52,
        yerr=stds,
        capsize=4,
        color=[SERIES_COLORS[i % len(SERIES_COLORS)] for i in range(len(conds))],
        alpha=0.82,
        edgecolor="#1F2937",
        linewidth=0.7,
    )
    rng = np.random.default_rng(42)
    all_pts: list[float] = []
    for i, c in enumerate(conds):
        p_means = [float(v) for v in proc_sums[c].get("per_process_means_ms", [])]
        all_pts.extend(p_means)
        if p_means:
            jitter = rng.uniform(-0.12, 0.12, size=len(p_means))
            ax_lat.scatter(i + jitter, p_means, color="#111827", s=30, zorder=5, label="Process mean" if i == 0 else None)
    y_top = max([*(m + s for m, s in zip(means, stds, strict=True)), *all_pts, 1.0]) * 1.18
    for i in range(len(conds)):
        ax_lat.text(i, means[i] + stds[i] + y_top * 0.02, f"{means[i]:.1f} ms", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(labels, fontsize=8.4)
    ax_lat.set_ylim(0, y_top)
    ax_lat.set_ylabel("Strict FP32 Pass Latency (ms, n=250)")
    n_blocks = exp_g6.get("num_blocks", "?")
    ax_lat.set_title(f"Process-Level Pass Latency\n({n_blocks} Independent Balanced Blocks; Bars: Mean ± SD)")
    ax_lat.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        f"Experiment G6: Isolated Memory Residency Ablation ({exp_g6.get('model', 'vit_b_16')}, B={exp_g6.get('batch_size', 32)}, TF32=False)",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return save_figure(fig, out_dir / "fig21_isolated_residency_ablation")


COMPILE_MODE_SHORT: dict[str, str] = {
    "eager_bf16_amp": "Eager BF16 AMP",
    "compile_default_bf16_amp": "torch.compile (default / Triton)",
    "compile_reduce_overhead_bf16_amp": "torch.compile (reduce-overhead / CUDAGraphs)",
}


def plot_linux_docker_triton_compile(exp_h: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 22: Experiment H — Linux Docker Native Triton torch.compile Speedup & Cold Compile Cost."""
    blocks = exp_h.get("blocks", [])
    if not blocks:
        return []

    models = sorted({str(b["model"]) for b in blocks})
    apply_publication_style()
    fig, axes = plt.subplots(1, len(models) + 1, figsize=(4.8 * len(models) + 4.4, 4.7), squeeze=False)
    pretty_m = {"resnet50": "ResNet-50", "vit_b_16": "ViT-B/16"}
    mode_colors = {
        "eager_bf16_amp": PALETTE["gray"],
        "compile_default_bf16_amp": PALETTE["blue"],
        "compile_reduce_overhead_bf16_amp": PALETTE["green"],
    }

    # Left panels: Speedup vs eager_fp32 across batch sizes per model (with 95% ratio-of-means CI)
    for m_idx, model_name in enumerate(models):
        ax = axes[0, m_idx]
        m_blocks = sorted([b for b in blocks if b["model"] == model_name], key=lambda x: int(x["batch_size"]))
        bs_list = [int(b["batch_size"]) for b in m_blocks]
        modes_present = [
            m for m in ("eager_bf16_amp", "compile_default_bf16_amp", "compile_reduce_overhead_bf16_amp")
            if any(m in b.get("active_modes", []) for b in m_blocks)
        ]
        if not modes_present:
            continue
        x = np.arange(len(bs_list))
        w = 0.72 / len(modes_present)
        y_max = 1.0
        for j, mode in enumerate(modes_present):
            vals: list[float] = []
            lo_e: list[float] = []
            hi_e: list[float] = []
            for blk in m_blocks:
                sp = blk.get("speedups_vs_eager_fp32", {}).get(mode)
                if sp and sp.get("point_estimate") is not None:
                    pt = float(sp["point_estimate"])
                    lo = float(sp["ci95_low"]) if sp.get("ci95_low") is not None else pt
                    hi = float(sp["ci95_high"]) if sp.get("ci95_high") is not None else pt
                    vals.append(pt)
                    lo_e.append(max(0.0, pt - lo))
                    hi_e.append(max(0.0, hi - pt))
                    y_max = max(y_max, hi)
                else:
                    vals.append(0.0)
                    lo_e.append(0.0)
                    hi_e.append(0.0)
            offset = (j - (len(modes_present) - 1) / 2.0) * w
            ax.bar(
                x + offset,
                vals,
                width=w,
                yerr=[lo_e, hi_e],
                capsize=3,
                label=COMPILE_MODE_SHORT.get(mode, mode),
                color=mode_colors.get(mode, SERIES_COLORS[j % len(SERIES_COLORS)]),
                edgecolor="#1F2937",
                linewidth=0.5,
            )
            for xi, v, he in zip(x + offset, vals, hi_e, strict=True):
                if v > 0:
                    ax.text(xi, v + he + y_max * 0.025, f"{v:.2f}×", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
        ax.axhline(1.0, color="#6B7280", linestyle="--", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"B={b}" for b in bs_list], fontsize=8.8)
        ax.set_ylim(0, y_max * 1.32)
        ax.set_ylabel("Speedup vs. Strict FP32 Eager (×)")
        ax.set_title(f"{pretty_m.get(model_name, model_name)}\n(Mean ± 95% Ratio-of-Means CI)")
        if m_idx == 0:
            ax.legend(loc="upper right", fontsize=7.0, framealpha=0.92)

    # Rightmost panel: One-time cold compile + first-pass time (seconds)
    ax_c = axes[0, len(models)]
    comp_labels: list[str] = []
    def_s: list[float] = []
    red_s: list[float] = []
    for blk in sorted(blocks, key=lambda b: (str(b["model"]), int(b["batch_size"]))):
        ms = blk.get("mode_summaries", {})
        c_def = float(ms.get("compile_default_bf16_amp", {}).get("cold_first_pass_s", 0.0))
        c_red = float(ms.get("compile_reduce_overhead_bf16_amp", {}).get("cold_first_pass_s", 0.0))
        if c_def > 0 or c_red > 0:
            m_tag = "RN50" if blk["model"] == "resnet50" else ("ViT" if blk["model"] == "vit_b_16" else blk["model"])
            comp_labels.append(f"{m_tag}\nB={blk['batch_size']}")
            def_s.append(c_def)
            red_s.append(c_red)
    if comp_labels:
        xc = np.arange(len(comp_labels))
        wc = 0.36
        ax_c.bar(xc - wc / 2, def_s, width=wc, label="default (Triton)", color=PALETTE["blue"], edgecolor="#1F2937", linewidth=0.5)
        ax_c.bar(xc + wc / 2, red_s, width=wc, label="reduce-overhead", color=PALETTE["green"], edgecolor="#1F2937", linewidth=0.5)
        c_top = max([*def_s, *red_s, 1.0]) * 1.22
        for i in range(len(comp_labels)):
            if def_s[i] > 0:
                ax_c.text(xc[i] - wc / 2, def_s[i] + c_top * 0.015, f"{def_s[i]:.1f}s", ha="center", va="bottom", fontsize=7.0)
            if red_s[i] > 0:
                ax_c.text(xc[i] + wc / 2, red_s[i] + c_top * 0.015, f"{red_s[i]:.1f}s", ha="center", va="bottom", fontsize=7.0)
        ax_c.set_xticks(xc)
        ax_c.set_xticklabels(comp_labels, fontsize=7.8)
        ax_c.set_ylim(0, c_top)
        ax_c.set_ylabel("Cold Compile + First Pass (s)")
        ax_c.set_title("One-Time Compile Overhead\n(Excluded From Steady State)")
        ax_c.legend(loc="upper right", fontsize=7.4)
    else:
        ax_c.text(0.5, 0.5, "No compiled modes active", ha="center", va="center", transform=ax_c.transAxes)
        ax_c.set_axis_off()

    env_tag = (
        f"Linux Docker ({exp_h.get('container_runtime') or 'container'}, Triton {exp_h.get('triton_version') or 'N/A'})"
        if exp_h.get("in_container")
        else f"{exp_h.get('os_platform', 'Host')} (Triton {exp_h.get('triton_version') or 'N/A'})"
    )
    fig.suptitle(
        f"Experiment H: Native Linux Triton torch.compile vs. Eager ({env_tag})",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return save_figure(fig, out_dir / "fig22_linux_docker_triton_compile")
