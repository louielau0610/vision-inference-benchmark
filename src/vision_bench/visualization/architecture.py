"""Draw the benchmark and offline analysis paths for reports and the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt

from vision_bench.visualization.style import save_figure

_INK = "#102842"
_TEXT = "#344E66"
_BLUE = "#185CCB"
_TEAL = "#007867"
_EDGE = "#CADAE6"


def generate_architecture_diagram(out_stem: Path) -> list[Path]:
    """Render the same diagram for both archived results and new benchmark runs."""
    # One layout unit is one point. Outline glyphs to preserve spacing on GitHub.
    with plt.rc_context({"svg.fonttype": "path", "svg.hashsalt": "vision-bench"}):
        fig = plt.figure(figsize=(960 / 72, 438 / 72), facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 960), ylim=(438, 0))
        ax.set_axis_off()
        _draw_pipeline(ax)
        return save_figure(fig, out_stem, dpi=144)


def _draw_pipeline(ax: plt.Axes) -> None:
    def panel(x, y, w, h, fill, border):
        ax.add_patch(
            patches.FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0,rounding_size=12",
                facecolor=fill, edgecolor=border, linewidth=1.2,
            )
        )

    def label(x, y, text, size=17, color=_TEXT, *, bold=False, mono=False):
        ax.text(
            x, y, text, fontsize=size, color=color, va="center",
            fontfamily="DejaVu Sans Mono" if mono else "DejaVu Sans",
            fontweight="bold" if bold else "normal",
        )

    def line(points, color, width=2):
        xs, ys = zip(*points, strict=True)
        ax.plot(xs, ys, color=color, linewidth=width, solid_capstyle="round",
                solid_joinstyle="round")

    def arrow(x1, y1, x2, y2, color="#54718D"):
        ax.add_patch(
            patches.FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15,
                linewidth=2, color=color, shrinkA=0, shrinkB=0,
            )
        )

    # Command and inputs to the experiment runner.
    panel(1, 1, 958, 435, "#F3F7FB", _EDGE)
    line([(25, 20), (34, 28), (25, 36)], _BLUE, 3)
    line([(39, 36), (49, 36)], _BLUE, 3)
    label(63, 29, "vision-bench", 20, _INK, bold=True, mono=True)
    label(244, 29, "Experiment runner", 18, _TEXT)
    label(621, 29, "YAML configuration  +  CLI overrides", 17, _TEXT)

    # Read left to right, then follow measurements down to the archive.
    stages = [
        (22, "Workloads", "Images and region crops", "Shared ViT features"),
        (344, "Inference", "PyTorch eager or compiled", "ONNX Runtime"),
        (666, "Measurements", "Latency, VRAM, top-1 flips", "Optional NVML telemetry"),
    ]
    for x, title, first, second in stages:
        panel(x, 58, 272, 123, "white", _EDGE)
        label(x + 58, 90, title, 20, _INK, bold=True)
        label(x + 16, 126, first, 16)
        label(x + 16, 151, second, 16)
    for x in (298, 620):
        arrow(x, 120, x + 41, 120)

    # Stacked inputs, accelerator and timing trace.
    for y in (78, 85, 92):
        points = [(40, y + 6), (53, y + 12), (66, y + 6)]
        if y == 78:
            points.extend([(53, y), (40, y + 6)])
        line(points, _BLUE)
    ax.add_patch(patches.Rectangle((364, 79), 21, 21, fill=False, edgecolor=_BLUE, lw=2))
    ax.add_patch(patches.Rectangle((370, 85), 9, 9, color=_BLUE))
    for d in (5, 11, 17):
        for edge, offset in ((0, -4), (21, 4)):
            line([(364 + edge, 79 + d), (364 + edge + offset, 79 + d)], _BLUE)
            line([(364 + d, 79 + edge), (364 + d, 79 + edge + offset)], _BLUE)
    line([(682, 91), (689, 91), (695, 78), (701, 102), (707, 87), (711, 91), (717, 91)], _BLUE)
    arrow(802, 184, 802, 210)

    panel(22, 214, 916, 86, _INK, _INK)
    label(42, 241, "Run archive", 20, "white", bold=True)
    label(42, 272, "Run ID, settings and JSON / CSV results", 16, "#D5E6F7")
    arrow(414, 257, 496, 257, "#A6C9EB")
    label(526, 241, "Artifact verification", 20, "#73E7D5", bold=True)
    label(526, 272, "Suite manifest, byte counts and SHA-256", 16, "white")

    # Both consumers can read the same recorded run without model inference.
    line([(715, 301), (715, 317), (247, 317)], "#54718D")
    for x, command, description in (
        (22, "report", "Markdown summaries and SVG / PNG plots"),
        (490, "diagnose", "Findings with per-run metric references"),
    ):
        arrow(x + 225, 317, x + 225, 335)
        panel(x, 339, 448, 78, "#F2FFFC", "#A0D7CF")
        label(x + 19, 363, f"vision-bench {command}", 18, _TEAL, bold=True, mono=True)
        label(x + 19, 393, description, 16, _INK)
