"""Command-line interface (`vision-bench`) for Vision Inference Benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vision_bench import __version__
from vision_bench.logging_utils import setup_logging
from vision_bench.provenance import (
    ProvenanceIntegrityError,
    migrate_artifacts_to_canonical_lf,
    migrate_legacy_results,
    validate_suite_manifest,
)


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
    p_doc = sub.add_parser("doctor", help="Inspect OS, CPU, GPU, CUDA, PyTorch, ORT, NVML, and container stack.")
    p_doc.add_argument("--json-out", type=str, default=None, help="Optional path to save JSON report.")
    p_doc.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional output directory to verify write permissions without leaving stray files.",
    )
    p_doc.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail with non-zero exit code unless CUDA is visible and real GPU execution succeeds.",
    )
    p_doc.add_argument(
        "--require-onnx-cuda",
        action="store_true",
        help="Fail with non-zero exit code unless ONNX Runtime CUDAExecutionProvider executes a real GPU op.",
    )
    p_doc.add_argument(
        "--require-telemetry",
        action="store_true",
        help="Fail with non-zero exit code unless read-only NVML GPU telemetry succeeds.",
    )

    # run
    p_run = sub.add_parser("run", help="Run enabled benchmark experiments from a YAML config.")
    p_run.add_argument("--config", required=True, type=str, help="Path to YAML config file.")
    p_run.add_argument(
        "--only",
        default=None,
        choices=["exp_a", "exp_b", "exp_c", "exp_d", "exp_e", "exp_f", "exp_f2", "exp_g", "exp_g6", "exp_h"],
        help="Run only a single experiment section from the config.",
    )
    p_run.add_argument("--device", default=None, help="Override config device ('auto', 'cuda', 'cpu').")
    p_run.add_argument("--output-dir", default=None, type=str, help="Override config output_dir.")
    p_run.add_argument("--data-dir", default=None, type=str, help="Override config data_dir.")

    # regions
    p_reg = sub.add_parser("regions", help="Run Experiment C: Region-level batched inference.")
    p_reg.add_argument("--config", required=True, type=str, help="Path to YAML config file.")
    p_reg.add_argument("--device", default=None, help="Override config device ('auto', 'cuda', 'cpu').")
    p_reg.add_argument("--output-dir", default=None, type=str, help="Override config output_dir.")
    p_reg.add_argument("--data-dir", default=None, type=str, help="Override config data_dir.")

    # profile
    p_prof = sub.add_parser("profile", help="Run Experiment E: Profiling and 2x2 ablation.")
    p_prof.add_argument("--config", required=True, type=str, help="Path to YAML config file.")
    p_prof.add_argument("--device", default=None, help="Override config device ('auto', 'cuda', 'cpu').")
    p_prof.add_argument("--output-dir", default=None, type=str, help="Override config output_dir.")
    p_prof.add_argument("--data-dir", default=None, type=str, help="Override config data_dir.")

    # adaptive
    p_adapt = sub.add_parser("adaptive", help="Run Experiment F: Adaptive precision inference.")
    p_adapt.add_argument("--config", required=True, type=str, help="Path to YAML config file.")
    p_adapt.add_argument("--device", default=None, help="Override config device ('auto', 'cuda', 'cpu').")
    p_adapt.add_argument("--output-dir", default=None, type=str, help="Override config output_dir.")
    p_adapt.add_argument("--data-dir", default=None, type=str, help="Override config data_dir.")

    # workload
    p_wl = sub.add_parser("workload", help="Run Experiment F2: Shared-image region vision workload.")
    p_wl.add_argument("--config", required=True, type=str, help="Path to YAML config file.")
    p_wl.add_argument("--device", default=None, help="Override config device ('auto', 'cuda', 'cpu').")
    p_wl.add_argument("--output-dir", default=None, type=str, help="Override config output_dir.")
    p_wl.add_argument("--data-dir", default=None, type=str, help="Override config data_dir.")

    # stability
    p_stab = sub.add_parser(
        "stability",
        help="Run Experiment G: GPU telemetry, FP32 baseline stability, and adaptive re-evaluation.",
    )
    p_stab.add_argument("--config", required=True, type=str, help="Path to YAML config file.")
    p_stab.add_argument("--device", default=None, help="Override config device ('auto', 'cuda', 'cpu').")
    p_stab.add_argument("--output-dir", default=None, type=str, help="Override config output_dir.")
    p_stab.add_argument("--data-dir", default=None, type=str, help="Override config data_dir.")

    # provenance audit / migrate (stdlib-only — no PyTorch import required!)
    p_prov = sub.add_parser("provenance", help="Audit or migrate suite provenance manifests.")
    p_prov.add_argument("--input", required=True, type=str, help="Results directory to inspect.")
    p_prov.add_argument(
        "--migrate-legacy",
        action="store_true",
        help="Migrate pre-v2 results into suite_manifest.json with honest legacy_unknown labels.",
    )
    p_prov.add_argument(
        "--migrate-lf",
        action="store_true",
        help="Safely migrate verified CRLF artifacts to canonical LF bytes (idempotent).",
    )

    # Diagnostics must work in the lightweight installation.
    p_diag = sub.add_parser(
        "diagnose",
        help="Run provenance-gated, evidence-cited performance diagnostics over verified suites.",
    )
    p_diag.add_argument(
        "--input",
        nargs="+",
        required=True,
        type=str,
        help="One or more verified result directories (vision_bench or DrosoNav schema).",
    )
    p_diag.add_argument(
        "--json-out",
        default=None,
        type=str,
        help="Optional path to write structured diagnostic JSON (canonical UTF-8 LF).",
    )
    p_diag.add_argument(
        "--markdown-out",
        default=None,
        type=str,
        help="Optional path to write verified Markdown diagnostic report (canonical UTF-8 LF).",
    )
    p_diag.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Allow diagnostic-only execution on unverified suites (explicitly stamped UNVERIFIED).",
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
    p_rep.add_argument(
        "--historical-results-dir",
        default=None,
        type=str,
        help=(
            "Optional verified historical results directory (e.g. results/full_gpu) for "
            "Experiment G historical Experiment F overlay in Figure 16."
        ),
    )
    p_rep.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Generate an explicitly marked UNVERIFIED diagnostic report even when integrity checks fail.",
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
    p_data.add_argument("--max-images", default=50, type=int, help="Max COCO val2017 subset images.")
    p_data.add_argument("--min-boxes", default=4, type=int, help="Minimum GT boxes per COCO image.")
    p_data.add_argument("--seed", default=42, type=int, help="Deterministic sampling seed.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    setup_logging(level=args.log_level)

    # Stdlib-only command path: executes cleanly without PyTorch / numpy / pandas / matplotlib
    if args.command == "provenance":
        in_dir = Path(args.input)
        if args.migrate_legacy:
            migrate_legacy_results(in_dir)
            print(f"Migrated legacy artifacts into {in_dir / 'suite_manifest.json'}")
        if args.migrate_lf:
            res = migrate_artifacts_to_canonical_lf(in_dir)
            print(
                f"Canonical LF migration status={res['status']} "
                f"migrated={res['migrated_count']} unchanged={res['unchanged_count']} "
                f"files_modified={len(res['files_modified'])}"
            )
            if res["blocked_artifacts"]:
                for b in res["blocked_artifacts"]:
                    print(
                        f"  BLOCKED: {b['experiment_name']} ({b['relative_path']}): {b['verification_status']}",
                        file=sys.stderr,
                    )
                return 2
        audit = validate_suite_manifest(in_dir)
        print(
            f"Provenance valid={audit.is_valid} manifest={audit.has_suite_manifest} "
            f"verified={audit.artifacts_verified}/{audit.artifacts_checked}"
        )
        print(
            f"Experiments audited ({len(audit.experiments_audited)}): "
            f"{', '.join(audit.experiments_audited)}"
        )
        for w in audit.warnings:
            print(f"  WARNING: {w}")
        for e in audit.errors:
            print(f"  ERROR: {e}", file=sys.stderr)
        return 0 if audit.is_valid else 2

    if args.command == "diagnose":
        from vision_bench.diagnose import (
            ProvenanceRejectionError,
            diagnose_suites,
        )
        from vision_bench.diagnose.synthesizer import NarrativeHallucinationError
        from vision_bench.io_utils import write_json_canonical, write_text_canonical
        from vision_bench.provenance import assert_not_protected_historical_dir

        try:
            inputs = [Path(path).resolve() for path in args.input]
            outputs = [Path(path).resolve() for path in (args.json_out, args.markdown_out) if path]
            if len(outputs) != len(set(outputs)):
                raise ValueError("JSON and Markdown outputs must be distinct.")
            for output in outputs:
                assert_not_protected_historical_dir(output)
                if any(output.is_relative_to(root) for root in inputs):
                    raise ValueError("Write diagnostic reports outside the input suites.")
            diag = diagnose_suites(
                args.input,
                allow_unverified=args.allow_unverified,
                strict_verification=True,
            )
            if args.json_out:
                write_json_canonical(Path(args.json_out), diag.to_dict())
            if args.markdown_out:
                write_text_canonical(Path(args.markdown_out), diag.narrative_markdown)
        except (ProvenanceRejectionError, NarrativeHallucinationError, ValueError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(
            f"Diagnosis status={diag.status} suites={len(diag.bundles)} "
            f"findings={len(diag.findings)} facts={len(diag.registry.facts)} "
            f"verifier_passed={diag.verification.passed} "
            f"(citations={diag.verification.citations_checked}, numbers={diag.verification.numbers_checked})"
        )
        for fd in diag.findings:
            print(f"  [{fd.severity}] {fd.finding_id} {fd.category.value}: {fd.title}")
        return 0

    if args.command == "doctor":
        from vision_bench.env_info import format_doctor_report, run_environment_doctor

        out_dir_check = Path(args.output_dir) if args.output_dir else None
        rep = run_environment_doctor(
            require_cuda=bool(args.require_cuda),
            require_onnx_cuda=bool(args.require_onnx_cuda),
            require_telemetry=bool(args.require_telemetry),
            output_dir=out_dir_check,
        )
        print(format_doctor_report(rep))
        if args.json_out:
            out_p = Path(args.json_out)
            try:
                rep.save(out_p)
                print(f"\nSaved environment snapshot to {out_p}")
            except OSError as exc:
                print(f"ERROR: Failed to write environment JSON to '{out_p}': {exc}", file=sys.stderr)
                return 2
        return 0 if rep.doctor_status != "FAIL" else 2

    if args.command in {"run", "regions", "profile", "adaptive", "workload", "stability"}:
        from vision_bench.benchmarks.runner import run_benchmark_suite
        from vision_bench.config import load_config

        cfg = load_config(args.config)
        if args.device:
            cfg.device = args.device
        if args.output_dir:
            cfg.output_dir = args.output_dir
        if args.data_dir:
            cfg.data_dir = args.data_dir

        fixed_only_map = {
            "regions": "exp_c",
            "profile": "exp_e",
            "adaptive": "exp_f",
            "workload": "exp_f2",
            "stability": "exp_g",
        }
        only_experiment = args.only if args.command == "run" else fixed_only_map[args.command]
        try:
            out_dir = run_benchmark_suite(cfg, only_experiment=only_experiment)
        except (PermissionError, RuntimeError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        label_map = {
            "run": "Benchmark",
            "regions": "Region batching benchmark",
            "profile": "Profiling benchmark",
            "adaptive": "Adaptive precision benchmark",
            "workload": "Region workload benchmark",
            "stability": "FP32 baseline stability benchmark",
        }
        print(f"{label_map[args.command]} completed. Results saved in: {out_dir}")
        return 0

    if args.command == "report":
        from vision_bench.visualization.plots import generate_all_reports_and_figures

        try:
            report_path, figs = generate_all_reports_and_figures(
                input_dir=args.input,
                figures_dir=args.figures_dir,
                allow_unverified=args.allow_unverified,
                historical_results_dir=args.historical_results_dir,
            )
        except ProvenanceIntegrityError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(f"Report written to: {report_path} ({len(figs) // 2} figures generated in SVG+PNG)")
        return 0

    if args.command == "data":
        from vision_bench.datasets.imagenette import ensure_imagenette
        from vision_bench.datasets.regions import ensure_coco_val_subset

        data_dir = Path(args.data_dir)
        if args.dataset in {"imagenette", "all"}:
            p = ensure_imagenette(data_dir, download=True)
            print(f"Imagenette2-320 ready at: {p}")
        if args.dataset in {"coco_regions", "all"}:
            p = ensure_coco_val_subset(
                data_dir,
                max_images=args.max_images,
                min_boxes_per_image=args.min_boxes,
                seed=args.seed,
                download=True,
            )
            print(f"COCO val2017 subset ready at: {p}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
