"""Top-level benchmark suite orchestrator with raw JSON & CSV persistence."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from vision_bench.benchmarks.exp_a_batching import run_experiment_a
from vision_bench.benchmarks.exp_b_precision import run_experiment_b
from vision_bench.benchmarks.exp_c_regions import run_experiment_c
from vision_bench.benchmarks.exp_d_backends import run_experiment_d
from vision_bench.config import SuiteConfig
from vision_bench.env_info import collect_environment_info
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.timing import resolve_device
from vision_bench.profiling.profiler import run_experiment_e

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
            if k in {"model_meta", "raw_trial_means_ms", "raw_trial_ips", "raw_trial_total_ms", "raw_trial_rps"}:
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


def run_benchmark_suite(
    cfg: SuiteConfig,
    only_experiment: str | None = None,
) -> Path:
    """Execute enabled benchmark experiments and persist full raw results."""
    output_dir = Path(cfg.output_dir)
    data_dir = Path(cfg.data_dir)
    cache_dir = Path(cfg.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(cfg.device)
    env_report = collect_environment_info()
    env_report.save(output_dir / "environment.json")
    _write_json(output_dir / "config_resolved.json", asdict(cfg))

    logger.info(
        "Starting suite='%s' device=%s seed=%d output_dir=%s",
        cfg.name,
        device,
        cfg.seed,
        output_dir,
    )

    manifest: dict[str, Any] = {
        "suite_name": cfg.name,
        "device": str(device),
        "seed": cfg.seed,
        "experiments_run": [],
    }

    def _should_run(key: str, enabled: bool) -> bool:
        if only_experiment is not None:
            return only_experiment == key
        return enabled

    if _should_run("exp_a", cfg.batch_scaling.enabled):
        logger.info("=== Running Experiment A: Batch Size Scaling ===")
        res_a = run_experiment_a(
            cfg=cfg.batch_scaling,
            device=device,
            seed=cfg.seed,
            pretrained=cfg.pretrained,
            allow_tf32=cfg.allow_tf32,
            randomize_order=cfg.randomize_order,
            cache_dir=cache_dir,
        )
        _write_json(output_dir / "exp_a_batch_scaling.json", res_a)
        _flatten_records_to_csv(res_a["records"], output_dir / "exp_a_batch_scaling.csv")
        manifest["experiments_run"].append("exp_a_batch_scaling")

    if _should_run("exp_b", cfg.precision_reliability.enabled):
        logger.info("=== Running Experiment B: Precision vs Reliability ===")
        res_b = run_experiment_b(
            cfg=cfg.precision_reliability,
            device=device,
            data_dir=data_dir,
            seed=cfg.seed,
            pretrained=cfg.pretrained,
            allow_tf32=cfg.allow_tf32,
            cache_dir=cache_dir,
        )
        _write_json(output_dir / "exp_b_precision_reliability.json", res_b)
        _flatten_records_to_csv(res_b["records"], output_dir / "exp_b_precision_reliability.csv")
        manifest["experiments_run"].append("exp_b_precision_reliability")

    if _should_run("exp_c", cfg.region_batching.enabled):
        logger.info("=== Running Experiment C: Region-Level Batched Inference ===")
        res_c = run_experiment_c(
            cfg=cfg.region_batching,
            device=device,
            data_dir=data_dir,
            seed=cfg.seed,
            pretrained=cfg.pretrained,
            allow_tf32=cfg.allow_tf32,
            randomize_order=cfg.randomize_order,
        )
        _write_json(output_dir / "exp_c_region_batching.json", res_c)
        _flatten_records_to_csv(res_c["records"], output_dir / "exp_c_region_batching.csv")
        manifest["experiments_run"].append("exp_c_region_batching")

    if _should_run("exp_d", cfg.backend_comparison.enabled):
        logger.info("=== Running Experiment D: Backend Comparison ===")
        res_d = run_experiment_d(
            cfg=cfg.backend_comparison,
            device=device,
            seed=cfg.seed,
            pretrained=cfg.pretrained,
            allow_tf32=cfg.allow_tf32,
            cache_dir=cache_dir,
        )
        _write_json(output_dir / "exp_d_backend_comparison.json", res_d)
        _flatten_records_to_csv(res_d["records"], output_dir / "exp_d_backend_comparison.csv")
        manifest["experiments_run"].append("exp_d_backend_comparison")

    if _should_run("exp_e", cfg.profiling.enabled):
        logger.info("=== Running Experiment E: Performance Profiling & Optimization ===")
        res_e = run_experiment_e(
            cfg=cfg.profiling,
            device=device,
            data_dir=data_dir,
            output_dir=output_dir,
            seed=cfg.seed,
            pretrained=cfg.pretrained,
            allow_tf32=cfg.allow_tf32,
        )
        _write_json(output_dir / "exp_e_profiling.json", res_e)
        manifest["experiments_run"].append("exp_e_profiling")

    _write_json(output_dir / "manifest.json", manifest)
    logger.info("Benchmark suite completed. Results written to %s", output_dir)
    return output_dir
