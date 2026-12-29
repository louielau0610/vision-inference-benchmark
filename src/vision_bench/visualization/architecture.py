"""Vector system architecture diagram generator (SVG + PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from vision_bench.visualization.style import PALETTE, apply_publication_style, save_figure


def generate_architecture_diagram(out_stem: Path) -> list[Path]:
    """Generate a clean publication-style system architecture diagram."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(14.6, 5.4))
    ax.set_xlim(0, 14.6)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def _box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: list[str],
        edge: str,
        fill: str,
        title_color: str = "#111827",
    ) -> None:
        patch = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.5,
            edgecolor=edge,
            facecolor=fill,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h - 0.28,
            title,
            ha="center",
            va="top",
            fontsize=10.2,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        body = "\n".join(lines)
        ax.text(
            x + w / 2,
            y + h - 0.66,
            body,
            ha="center",
            va="top",
            fontsize=8.2,
            color="#374151",
            linespacing=1.38,
            zorder=3,
        )

    def _arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#4B5563",
                "lw": 1.6,
                "mutation_scale": 14,
            },
            zorder=4,
        )

    # Header
    ax.text(
        7.3,
        5.12,
        "Vision Inference Benchmark — System Architecture",
        ha="center",
        va="top",
        fontsize=13.2,
        fontweight="bold",
        color="#111827",
    )
    ax.text(
        7.3,
        4.76,
        "End-to-end reproducible workflow from dataset provenance and region micro-batching to backend execution, profiling, and statistical audit",
        ha="center",
        va="top",
        fontsize=9.1,
        color="#4B5563",
    )

    # Stage 1: Inputs & Models
    _box(
        0.25,
        2.15,
        2.55,
        2.20,
        "1. Inputs & Models",
        [
            "Datasets:",
            "• Synthetic (fixed-seed perf)",
            "• Imagenette -> IN-1K (acc)",
            "• COCO Multi-Region Crops",
            "Registry: ResNet-50, ViT-B/16,",
            "MobileNetV3, CLIP ViT-B/32",
        ],
        edge=PALETTE["blue"],
        fill="#F0F7FC",
    )

    # Stage 2: Region & Batch Orchestration
    _box(
        3.15,
        2.15,
        2.70,
        2.20,
        "2. Batching & Workloads",
        [
            "BBox Validation & Clamping",
            "Region Batching & Adapters:",
            "• Sequential / Per- / Cross-Img",
            "• Dynamic Micro-Batching",
            "• Shared-Img + Focal Crops",
            "OOM Backoff & ID Ordering",
        ],
        edge=PALETTE["green"],
        fill="#EFFAF5",
    )

    # Stage 3: Precision & Inference Backends
    _box(
        6.20,
        2.15,
        2.80,
        2.20,
        "3. Precision & Backends",
        [
            "Precision & Adaptive Engine:",
            "• FP32 (TF32=False) / AMP / Cast",
            "• Confidence-Aware Fallback",
            "Backends (No Silent Fallback):",
            "• PyTorch Eager & torch.compile",
            "• ONNX Runtime CUDA / TRT",
        ],
        edge=PALETTE["orange"],
        fill="#FDF4EF",
    )

    # Stage 4: Timing & Profiling Instrumentation
    _box(
        9.35,
        2.15,
        2.45,
        2.20,
        "4. Instrumentation",
        [
            "Warmup & Synchronization",
            "CUDA Events / perf_counter",
            "Randomized Trial Ordering",
            "Peak Alloc & Reserved VRAM",
            "torch.profiler (CPU + CUDA)",
            "Controlled A/B Optimization",
        ],
        edge=PALETTE["purple"],
        fill="#FAF2F7",
    )

    # Stage 5: Statistical Audit & Artifacts
    _box(
        12.15,
        2.15,
        2.20,
        2.20,
        "5. Statistical Audit",
        [
            "Mean, Median, P95/P99",
            "Bootstrap 95% CI",
            "Paired McNemar Test",
            "Logit MAE, CosSim, KL",
            "Margin-Stratified Flips",
            "JSON / CSV / SVG / MD",
        ],
        edge=PALETTE["charcoal"],
        fill="#F3F4F6",
    )

    # Arrows across top row
    _arrow(2.80, 3.25, 3.15, 3.25)
    _arrow(5.85, 3.25, 6.20, 3.25)
    _arrow(9.00, 3.25, 9.35, 3.25)
    _arrow(11.80, 3.25, 12.15, 3.25)

    # Bottom Reproducibility & Control Plane bar
    _box(
        0.25,
        0.35,
        14.10,
        1.25,
        "Reproducibility, Provenance & CLI Control Plane",
        [
            "YAML Configs (quickstart / full_gpu / regions / profiling / adaptive / region_workload)   |   CLI: doctor · run · regions · profile · adaptive · workload · provenance · report",
            "Per-Run Provenance & Suite Manifest (Run ID, Git SHA, Dirty Flag, SHA-256 Artifacts, TF32 State)   |   pytest Suite + Ruff + GitHub Actions CI",
        ],
        edge="#9CA3AF",
        fill="#F9FAFB",
    )

    # Upward control arrows
    for cx in [1.52, 4.50, 7.60, 10.57, 13.25]:
        _arrow(cx, 1.60, cx, 2.15)

    return save_figure(fig, out_stem)
