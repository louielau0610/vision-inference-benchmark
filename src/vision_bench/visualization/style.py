"""NeurIPS/ICML publication styling helpers for matplotlib figures."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl

# Configure headless-safe backend BEFORE importing pyplot so Linux containers without DISPLAY never fail.
if not os.environ.get("MPLBACKEND"):
    mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colorblind-safe publication palette
PALETTE: dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "charcoal": "#2B2D42",
    "gray": "#6C757D",
    "light_gray": "#E5E7EB",
}

SERIES_COLORS: list[str] = [
    PALETTE["blue"],
    PALETTE["orange"],
    PALETTE["green"],
    PALETTE["purple"],
    PALETTE["amber"],
    PALETTE["sky"],
    PALETTE["charcoal"],
]

SERIES_MARKERS: list[str] = ["o", "s", "^", "D", "v", "P", "X"]


def apply_publication_style() -> None:
    """Apply clean, restrained NeurIPS/ICML visual defaults."""
    mpl.use("Agg")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#D1D5DB",
            "legend.framealpha": 0.95,
            "lines.linewidth": 2.0,
            "lines.markersize": 6.0,
            "errorbar.capsize": 3.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig: plt.Figure, out_stem: Path, dpi: int = 300) -> list[Path]:
    """Save figure as both vector SVG and high-resolution PNG."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    svg_path = out_stem.with_suffix(".svg")
    png_path = out_stem.with_suffix(".png")
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return [svg_path, png_path]
