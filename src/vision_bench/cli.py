"""Command-line interface (`vision-bench`) for Vision Inference Benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vision_bench import __version__
from vision_bench.benchmarks.runner import run_benchmark_suite
from vision_bench.config import load_config
from vision_bench.datasets.imagenette import ensure_imagenette
from vision_bench.datasets.regions import ensure_coco_val_subset
from vision_bench.env_info import collect_environment_info, format_doctor_report
from vision_bench.logging_utils import setup_logging
from vision_bench.provenance import migrate_legacy_results, validate_suite_manifest
from vision_bench.visualization.plots import generate_all_reports_and_figures


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vision-bench",
        description="Reproducible vision inference benchmarking, numerical reliability, and region-batching suite.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Inspect OS, CPU, GPU, CUDA, PyTorch, ORT, and TensorRT.")
    p_doc.add_argument("--json-out", type=str, default=None, help="Optional path to save JSON report.")

    # run
    p_run = sub.add_parser("run", help="Run enabled benchmark experiments from a YAML config.")
    p_run.add_argument("--config", required=True, type=str, help="Path to YAML config file.")
    p_run.add_argument(
        "--only",
        default=None,
        choices=["exp_a", "exp_b", "exp_c", "exp_d", "exp_e", "exp_f", "exp_f2"],
        help="Run only a single experiment section from the config.",
    )
    p_run.add_argument("--device", default=None, help="Override config device ('auto', 'cuda', 'cpu').")

    # regions
    p_reg = sub.add_parser("regions", help="Run Experiment C: Region-level batched inference.")
    p_reg.add_argument("--config", required=True, type=str, help="Path to YAML config file.")
    p_reg.add_argument("--device", default=None, help="Override config device ('auto', 'cuda', 'cpu').")

    # profile
    p_prof = sub.add_parser("profile", help="Run Experiment E: Profiling and 2x2 ablation.")
    p_prof.add_argument("--config", required=True, type=str, help="Path to YAML config file.")
    p_prof.add_argument("--device", default=None, help="Override config device ('auto', 'cuda', 'cpu').")

    # adaptive
    p_adapt = sub.add_parser("adaptive", help="Run Experiment F: Adaptive precision inference.")
    p_adapt.add_argument("--config", required=True, type=str, help="Path to YAML config file.")
    p_adapt.add_argument("--device", default=None, help="Override config device ('auto', 'cuda', 'cpu').")

    # workload
    p_wl = sub.add_parser("workload", help="Run Experiment F2: Shared-image region vision workload.")
    p_wl.add_argument("--config", required=True, type=str, help="Path to YAML config file.")
    p_wl.add_argument("--device", default=None, help="Override config device ('auto', 'cuda', 'cpu').")

    # provenance audit / migrate
    p_prov = sub.add_parser("provenance", help="Audit or migrate suite provenance manifests.")
    p_prov.add_argument("--input", required=True, type=str, help="Results directory to inspect.")
    p_prov.add_argument(
        "--migrate-legacy",
        action="store_true",
        help="Migrate pre-v2 results into suite_manifest.json with honest legacy_unknown labels.",
    )

    # report
    p_rep = sub.add_parser("report", help="Generate Markdown report and SVG/PNG figures from raw results.")
    p_rep.add_argument("--input", required=True, type=str, help="Results directory containing raw JSON files.")
    p_rep.add_argument(
        "--figures-dir",
        default=None,
        type=str,
        help="Optional output directory for SVG/PNG figures (defaults to <input>/figures).",
    )

    # data
    p_data = sub.add_parser("data", help="Download and cache public datasets (Imagenette, COCO subset).")
    p_data.add_argument(
        "--dataset",
        required=True,
        choices=["imagenette", "coco_regions", "all"],
        help="Dataset to prepare.",
    )
    p_data.add_argument("--data-dir", default="data", type=str, help="Local dataset cache directory.")
    p_data.add_argument("--max-images", default=32, type=int, help="Max COCO val2017 subset images.")
    p_data.add_argument("--seed", default=42, type=int, help="Deterministic sampling seed.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    setup_logging(level=args.log_level)

    if args.command == "doctor":
        rep = collect_environment_info()
        print(format_doctor_report(rep))
        if args.json_out:
            out_p = Path(args.json_out)
            rep.save(out_p)
            print(f"\nSaved environment snapshot to {out_p}")
        return 0

    if args.command == "run":
        cfg = load_config(args.config)
        if args.device:
            cfg.device = args.device
        out_dir = run_benchmark_suite(cfg, only_experiment=args.only)
        print(f"Benchmark completed. Results saved in: {out_dir}")
        return 0

    if args.command == "regions":
        cfg = load_config(args.config)
        if args.device:
            cfg.device = args.device
        out_dir = run_benchmark_suite(cfg, only_experiment="exp_c")
        print(f"Region batching benchmark completed. Results saved in: {out_dir}")
        return 0

    if args.command == "profile":
        cfg = load_config(args.config)
        if args.device:
            cfg.device = args.device
        out_dir = run_benchmark_suite(cfg, only_experiment="exp_e")
        print(f"Profiling benchmark completed. Results saved in: {out_dir}")
        return 0

    if args.command == "adaptive":
        cfg = load_config(args.config)
        if args.device:
            cfg.device = args.device
        out_dir = run_benchmark_suite(cfg, only_experiment="exp_f")
        print(f"Adaptive precision benchmark completed. Results saved in: {out_dir}")
        return 0

    if args.command == "workload":
        cfg = load_config(args.config)
        if args.device:
            cfg.device = args.device
        out_dir = run_benchmark_suite(cfg, only_experiment="exp_f2")
        print(f"Region workload benchmark completed. Results saved in: {out_dir}")
        return 0

    if args.command == "provenance":
        in_dir = Path(args.input)
        if args.migrate_legacy:
            migrate_legacy_results(in_dir)
            print(f"Migrated legacy artifacts into {in_dir / 'suite_manifest.json'}")
        audit = validate_suite_manifest(in_dir)
        print(f"Provenance valid={audit.is_valid} manifest={audit.has_suite_manifest}")
        print(f"Experiments audited ({len(audit.experiments_audited)}): {', '.join(audit.experiments_audited)}")
        for w in audit.warnings:
            print(f"  WARNING: {w}")
        for e in audit.errors:
            print(f"  ERROR: {e}")
        return 0 if audit.is_valid else 2

    if args.command == "report":
        report_path, figs = generate_all_reports_and_figures(
            input_dir=args.input,
            figures_dir=args.figures_dir,
        )
        print(f"Report written to: {report_path} ({len(figs) // 2} figures generated in SVG+PNG)")
        return 0

    if args.command == "data":
        data_dir = Path(args.data_dir)
        if args.dataset in {"imagenette", "all"}:
            p = ensure_imagenette(data_dir, download=True)
            print(f"Imagenette2-320 ready at: {p}")
        if args.dataset in {"coco_regions", "all"}:
            p = ensure_coco_val_subset(
                data_dir, max_images=args.max_images, seed=args.seed, download=True
            )
            print(f"COCO val2017 subset ready at: {p}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
