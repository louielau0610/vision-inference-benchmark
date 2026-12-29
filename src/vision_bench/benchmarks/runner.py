"""Top-level benchmark suite orchestrator with per-run provenance and incremental manifests."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from vision_bench.benchmarks.exp_a_batching import run_experiment_a
from vision_bench.benchmarks.exp_b_precision import run_experiment_b
from vision_bench.benchmarks.exp_c_regions import run_experiment_c
from vision_bench.benchmarks.exp_d_backends import run_experiment_d
from vision_bench.config import SuiteConfig
from vision_bench.env_info import EnvironmentReport, collect_environment_info
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.timing import resolve_device
from vision_bench.profiling.profiler import run_experiment_e
from vision_bench.provenance import (
    begin_experiment_run,
    finalize_experiment_run,
)

logger = get_logger("benchmarks.runner")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _flatten_records_to_csv(records: list[dict[str, Any]], csv_path: Path) -> None:
    """Export flat scalar metrics to CSV while raw nested data stays in JSON."""
    if not records:
        return
    flat_rows: list[dict[str, Any]] = []
    for rec in records:
        row: dict[str, Any] = {}
        for k, v in rec.items():
            if k in {
                "model_meta",
                "raw_trial_means_ms",
                "raw_trial_ips",
                "raw_trial_total_ms",
                "raw_trial_rps",
            }:
                continue
            if isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    if not isinstance(sub_v, (list, dict)):
                        row[f"{k}_{sub_k}"] = sub_v
            elif not isinstance(v, list):
                row[k] = v
        flat_rows.append(row)
    df = pd.DataFrame(flat_rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def _execute_tracked_experiment(
    *,
    output_dir: Path,
    suite_name: str,
    experiment_name: str,
    json_filename: str,
    csv_filename: str | None,
    device_str: str,
    seed: int,
    env: EnvironmentReport,
    resolved_config: dict[str, Any],
    measurement_protocol: dict[str, Any],
    models: list[str],
    dataset: str,
    precision_modes: list[str],
    run_fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Execute one experiment with isolated run_id provenance, non-destructive persistence, and failure safety."""
    prov, run_dir = begin_experiment_run(
        output_dir=output_dir,
        suite_name=suite_name,
        experiment_name=experiment_name,
        device=device_str,
        seed=seed,
        env=env,
        resolved_config=resolved_config,
        measurement_protocol=measurement_protocol,
        models=models,
        dataset=dataset,
        precision_modes=precision_modes,
    )

    try:
        payload = run_fn()
        payload["provenance_ref"] = {
            "run_id": prov.run_id,
            "provenance_path": f"runs/{prov.run_id}/provenance.json",
            "git_commit": prov.git_commit,
            "git_dirty": prov.git_dirty,
            "timestamp_utc": prov.timestamp_utc,
        }

        run_json = run_dir / json_filename
        top_json = output_dir / json_filename
        _write_json(run_json, payload)
        shutil.copy2(run_json, top_json)

        artifacts: list[tuple[str, Path, Path | None]] = [("raw_json", top_json, run_json)]

        if csv_filename is not None and payload.get("records"):
            run_csv = run_dir / csv_filename
            top_csv = output_dir / csv_filename
            _flatten_records_to_csv(payload["records"], run_csv)
            shutil.copy2(run_csv, top_csv)
            artifacts.append(("summary_csv", top_csv, run_csv))

        finalize_experiment_run(
            output_dir=output_dir,
            run_dir=run_dir,
            prov=prov,
            payload=payload,
            artifact_paths=artifacts,
            error=None,
        )
        return payload
    except BaseException as exc:
        finalize_experiment_run(
            output_dir=output_dir,
            run_dir=run_dir,
            prov=prov,
            payload=None,
            artifact_paths=[],
            error=exc,
        )
        raise


def run_benchmark_suite(
    cfg: SuiteConfig,
    only_experiment: str | None = None,
) -> Path:
    """Execute enabled benchmark experiments incrementally without clobbering sibling provenance."""
    output_dir = Path(cfg.output_dir)
    data_dir = Path(cfg.data_dir)
    cache_dir = Path(cfg.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(cfg.device)
    env_report = collect_environment_info()

    # Preserve top-level environment.json only if none exists yet; per-run snapshots live in runs/<run_id>/
    top_env = output_dir / "environment.json"
    if not top_env.exists():
        env_report.save(top_env)

    logger.info(
        "Starting suite='%s' device=%s seed=%d output_dir=%s git=%s(%s)",
        cfg.name,
        device,
        cfg.seed,
        output_dir,
        (env_report.git_commit or "none")[:10],
        env_report.git_status_note,
    )

    def _should_run(key: str, enabled: bool) -> bool:
        if only_experiment is not None:
            return only_experiment == key
        return enabled

    if _should_run("exp_a", cfg.batch_scaling.enabled):
        logger.info("=== Running Experiment A: Batch Size Scaling ===")
        _execute_tracked_experiment(
            output_dir=output_dir,
            suite_name=cfg.name,
            experiment_name="exp_a_batch_scaling",
            json_filename="exp_a_batch_scaling.json",
            csv_filename="exp_a_batch_scaling.csv",
            device_str=str(device),
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": {
                    "name": cfg.name,
                    "seed": cfg.seed,
                    "device": str(device),
                    "pretrained": cfg.pretrained,
                    "allow_tf32": cfg.allow_tf32,
                    "randomize_order": cfg.randomize_order,
                },
                "batch_scaling": asdict(cfg.batch_scaling),
            },
            measurement_protocol={
                "warmup_iters": cfg.batch_scaling.warmup_iters,
                "timed_iters": cfg.batch_scaling.timed_iters,
                "num_trials": cfg.batch_scaling.num_trials,
                "randomize_order": cfg.randomize_order,
                "timing_mechanism": "cuda_events" if device.type == "cuda" else "perf_counter",
            },
            models=list(cfg.batch_scaling.models),
            dataset="synthetic_gaussian",
            precision_modes=list(cfg.batch_scaling.precisions),
            run_fn=lambda: run_experiment_a(
                cfg=cfg.batch_scaling,
                device=device,
                seed=cfg.seed,
                pretrained=cfg.pretrained,
                allow_tf32=cfg.allow_tf32,
                randomize_order=cfg.randomize_order,
                cache_dir=cache_dir,
            ),
        )

    if _should_run("exp_b", cfg.precision_reliability.enabled):
        logger.info("=== Running Experiment B: Precision vs Reliability ===")
        _execute_tracked_experiment(
            output_dir=output_dir,
            suite_name=cfg.name,
            experiment_name="exp_b_precision_reliability",
            json_filename="exp_b_precision_reliability.json",
            csv_filename="exp_b_precision_reliability.csv",
            device_str=str(device),
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": {
                    "name": cfg.name,
                    "seed": cfg.seed,
                    "device": str(device),
                    "pretrained": cfg.pretrained,
                    "allow_tf32": cfg.allow_tf32,
                },
                "precision_reliability": asdict(cfg.precision_reliability),
            },
            measurement_protocol={
                "batch_size": cfg.precision_reliability.batch_size,
                "max_samples": cfg.precision_reliability.max_samples,
                "reference_precision": "fp32_no_tf32",
            },
            models=list(cfg.precision_reliability.models),
            dataset=cfg.precision_reliability.dataset,
            precision_modes=list(cfg.precision_reliability.precisions),
            run_fn=lambda: run_experiment_b(
                cfg=cfg.precision_reliability,
                device=device,
                data_dir=data_dir,
                seed=cfg.seed,
                pretrained=cfg.pretrained,
                allow_tf32=cfg.allow_tf32,
                cache_dir=cache_dir,
            ),
        )

    if _should_run("exp_c", cfg.region_batching.enabled):
        logger.info("=== Running Experiment C: Region-Level Batched Inference ===")
        _execute_tracked_experiment(
            output_dir=output_dir,
            suite_name=cfg.name,
            experiment_name="exp_c_region_batching",
            json_filename="exp_c_region_batching.json",
            csv_filename="exp_c_region_batching.csv",
            device_str=str(device),
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": {
                    "name": cfg.name,
                    "seed": cfg.seed,
                    "device": str(device),
                    "pretrained": cfg.pretrained,
                    "allow_tf32": cfg.allow_tf32,
                    "randomize_order": cfg.randomize_order,
                },
                "region_batching": asdict(cfg.region_batching),
            },
            measurement_protocol={
                "warmup_trials": cfg.region_batching.warmup_trials,
                "num_trials": cfg.region_batching.num_trials,
                "max_batch_size": cfg.region_batching.max_batch_size,
                "randomize_order": cfg.randomize_order,
            },
            models=list(cfg.region_batching.models),
            dataset=cfg.region_batching.dataset,
            precision_modes=[cfg.region_batching.precision],
            run_fn=lambda: run_experiment_c(
                cfg=cfg.region_batching,
                device=device,
                data_dir=data_dir,
                seed=cfg.seed,
                pretrained=cfg.pretrained,
                allow_tf32=cfg.allow_tf32,
                randomize_order=cfg.randomize_order,
            ),
        )

    if _should_run("exp_d", cfg.backend_comparison.enabled):
        logger.info("=== Running Experiment D: Backend Comparison ===")
        _execute_tracked_experiment(
            output_dir=output_dir,
            suite_name=cfg.name,
            experiment_name="exp_d_backend_comparison",
            json_filename="exp_d_backend_comparison.json",
            csv_filename="exp_d_backend_comparison.csv",
            device_str=str(device),
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": {
                    "name": cfg.name,
                    "seed": cfg.seed,
                    "device": str(device),
                    "pretrained": cfg.pretrained,
                    "allow_tf32": cfg.allow_tf32,
                },
                "backend_comparison": asdict(cfg.backend_comparison),
            },
            measurement_protocol={
                "warmup_iters": cfg.backend_comparison.warmup_iters,
                "timed_iters": cfg.backend_comparison.timed_iters,
                "num_trials": cfg.backend_comparison.num_trials,
                "strict_no_cpu_fallback": cfg.backend_comparison.strict_no_cpu_fallback,
            },
            models=list(cfg.backend_comparison.models),
            dataset="synthetic_gaussian",
            precision_modes=list(cfg.backend_comparison.precisions),
            run_fn=lambda: run_experiment_d(
                cfg=cfg.backend_comparison,
                device=device,
                seed=cfg.seed,
                pretrained=cfg.pretrained,
                allow_tf32=cfg.allow_tf32,
                cache_dir=cache_dir,
            ),
        )

    if _should_run("exp_e", cfg.profiling.enabled):
        logger.info("=== Running Experiment E: Performance Profiling & 2x2 Ablation ===")
        _execute_tracked_experiment(
            output_dir=output_dir,
            suite_name=cfg.name,
            experiment_name="exp_e_profiling",
            json_filename="exp_e_profiling.json",
            csv_filename="exp_e_profiling.csv",
            device_str=str(device),
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": {
                    "name": cfg.name,
                    "seed": cfg.seed,
                    "device": str(device),
                    "pretrained": cfg.pretrained,
                    "allow_tf32": cfg.allow_tf32,
                },
                "profiling": asdict(cfg.profiling),
            },
            measurement_protocol={
                "warmup_trials": cfg.profiling.warmup_trials,
                "num_trials": cfg.profiling.num_trials,
                "max_batch_size": cfg.profiling.max_batch_size,
                "factorial_design": "2x2 (PIL_CPU/GPU_Tensor x NCHW/Channels_Last)",
            },
            models=[cfg.profiling.model],
            dataset="imagenette_regions",
            precision_modes=[cfg.profiling.precision],
            run_fn=lambda: run_experiment_e(
                cfg=cfg.profiling,
                device=device,
                data_dir=data_dir,
                output_dir=output_dir,
                seed=cfg.seed,
                pretrained=cfg.pretrained,
                allow_tf32=cfg.allow_tf32,
            ),
        )

    if _should_run("exp_f", cfg.adaptive_precision.enabled):
        from vision_bench.benchmarks.exp_f_adaptive import run_experiment_f

        logger.info("=== Running Experiment F: Adaptive Precision Inference ===")
        _execute_tracked_experiment(
            output_dir=output_dir,
            suite_name=cfg.name,
            experiment_name="exp_f_adaptive_precision",
            json_filename="exp_f_adaptive_precision.json",
            csv_filename="exp_f_adaptive_precision.csv",
            device_str=str(device),
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": {
                    "name": cfg.name,
                    "seed": cfg.seed,
                    "device": str(device),
                    "pretrained": cfg.pretrained,
                    "allow_tf32": cfg.allow_tf32,
                    "randomize_order": cfg.randomize_order,
                },
                "adaptive_precision": asdict(cfg.adaptive_precision),
            },
            measurement_protocol={
                "calibration_fraction": cfg.adaptive_precision.calibration_fraction,
                "timing_batch_sizes": cfg.adaptive_precision.timing_batch_sizes,
                "timing_trials": cfg.adaptive_precision.timing_trials,
                "randomize_order": cfg.randomize_order,
            },
            models=list(cfg.adaptive_precision.models),
            dataset=cfg.adaptive_precision.dataset,
            precision_modes=list(cfg.adaptive_precision.low_precisions),
            run_fn=lambda: run_experiment_f(
                cfg=cfg.adaptive_precision,
                device=device,
                data_dir=data_dir,
                seed=cfg.seed,
                pretrained=cfg.pretrained,
                randomize_order=cfg.randomize_order,
                cache_dir=cache_dir,
            ),
        )

    if _should_run("exp_f2", cfg.region_workload.enabled):
        from vision_bench.workloads.exp_f2_region_workload import run_experiment_f2

        logger.info("=== Running Experiment F2: Shared-Image Region Vision Workload ===")
        _execute_tracked_experiment(
            output_dir=output_dir,
            suite_name=cfg.name,
            experiment_name="exp_f2_region_workload",
            json_filename="exp_f2_region_workload.json",
            csv_filename="exp_f2_region_workload.csv",
            device_str=str(device),
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": {
                    "name": cfg.name,
                    "seed": cfg.seed,
                    "device": str(device),
                    "pretrained": cfg.pretrained,
                    "allow_tf32": cfg.allow_tf32,
                },
                "region_workload": asdict(cfg.region_workload),
            },
            measurement_protocol={
                "num_images": cfg.region_workload.num_images,
                "crop_batch_sizes": cfg.region_workload.crop_batch_sizes,
                "num_trials": cfg.region_workload.num_trials,
            },
            models=[cfg.region_workload.backbone],
            dataset=cfg.region_workload.dataset,
            precision_modes=list(cfg.region_workload.precisions),
            run_fn=lambda: run_experiment_f2(
                cfg=cfg.region_workload,
                device=device,
                data_dir=data_dir,
                seed=cfg.seed,
                pretrained=cfg.pretrained,
                allow_tf32=cfg.allow_tf32,
            ),
        )

    logger.info("Benchmark suite completed. Results written to %s", output_dir)
    return output_dir
