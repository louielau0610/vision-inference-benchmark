"""Publication-grade figure generation and Markdown report builder."""

from vision_bench.visualization.architecture import generate_architecture_diagram
from vision_bench.visualization.plots import generate_all_reports_and_figures

__all__ = [
    "generate_all_reports_and_figures",
    "generate_architecture_diagram",
]
