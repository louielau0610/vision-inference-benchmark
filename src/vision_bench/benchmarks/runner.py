"""Top-level benchmark suite orchestrator with per-run provenance and incremental manifests."""

from __future__ import annotations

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
from vision_bench.env_info import (
    EnvironmentReport,
    collect_environment_info,
    probe_output_dir_writability,
)
from vision_bench.io_utils import write_json_canonical
from vision_bench.logging_utils import get_logger
from vision_bench.metrics.timing import resolve_device
from vision_bench.profiling.profiler import run_experiment_e
from vision_bench.provenance import (
    assert_not_protected_historical_dir,
    begin_experiment_run,
    finalize_experiment_run,
)

logger = get_logger("benchmarks.runner")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    write_json_canonical(path, payload)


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
    df.to_csv(csv_path, index=False, lineterminator="\n")


def _execute_tracked_experiment(
    *,
    output_dir: Path,
    suite_name: str,
    experiment_name: str,
    json_filename: str,
    csv_filename: str | None,
    device_str: str,
    requested_device: str | None = None,
    seed: int,
    env: EnvironmentReport,
    resolved_config: dict[str, Any],
    measurement_protocol: dict[str, Any],
    models: list[str],
    dataset: str,
    precision_modes: list[str],
    run_fn: Callable[[], dict[str, Any]],
    extra_artifacts_fn: Callable[[dict[str, Any], Path, Path], list[tuple[str, Path, Path | None]]] | None = None,
) -> dict[str, Any]:
    """Execute one experiment with isolated run_id provenance, non-destructive persistence, and failure safety."""
    prov, run_dir = begin_experiment_run(
        output_dir=output_dir,
        suite_name=suite_name,
        experiment_name=experiment_name,
        device=device_str,
        requested_device=requested_device,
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
            "deployment_context": prov.deployment_context,
        }

        artifacts: list[tuple[str, Path, Path | None]] = []
        if extra_artifacts_fn is not None:
            artifacts.extend(extra_artifacts_fn(payload, output_dir, run_dir))

        run_json = run_dir / json_filename
        top_json = output_dir / json_filename
        _write_json(run_json, payload)
        top_json.write_bytes(run_json.read_bytes())

        artifacts.insert(0, ("raw_json", top_json, run_json))

        if csv_filename is not None and payload.get("records"):
            run_csv = run_dir / csv_filename
            top_csv = output_dir / csv_filename
            _flatten_records_to_csv(payload["records"], run_csv)
            top_csv.write_bytes(run_csv.read_bytes())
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

    assert_not_protected_historical_dir(output_dir)
    device = resolve_device(cfg.device)
    writable, w_detail = probe_output_dir_writability(output_dir)
    if not writable:
        raise PermissionError(f"Output directory is not writable: {w_detail}")
    output_dir.mkdir(parents=True, exist_ok=True)

    from vision_bench.metrics.timing import configure_tf32

    configure_tf32(cfg.allow_tf32)
    env_report = collect_environment_info(work_dir=output_dir)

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

    def _suite_meta(*, include_randomize: bool = True) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "name": cfg.name,
            "seed": cfg.seed,
            "device": str(device),
            "pretrained": cfg.pretrained,
            "allow_tf32": cfg.allow_tf32,
            "data_dir": str(cfg.data_dir),
            "output_dir": str(cfg.output_dir),
        }
        if include_randomize:
            meta["randomize_order"] = cfg.randomize_order
        return meta

    if _should_run("exp_a", cfg.batch_scaling.enabled):
        logger.info("=== Running Experiment A: Batch Size Scaling ===")
        _execute_tracked_experiment(
            output_dir=output_dir,
            suite_name=cfg.name,
            experiment_name="exp_a_batch_scaling",
            json_filename="exp_a_batch_scaling.json",
            csv_filename="exp_a_batch_scaling.csv",
            device_str=str(device),
            requested_device=cfg.device,
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": _suite_meta(include_randomize=True),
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
            requested_device=cfg.device,
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": _suite_meta(include_randomize=False),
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
            requested_device=cfg.device,
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": _suite_meta(include_randomize=True),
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
            requested_device=cfg.device,
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": _suite_meta(include_randomize=False),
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
            requested_device=cfg.device,
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": _suite_meta(include_randomize=False),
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
            requested_device=cfg.device,
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": _suite_meta(include_randomize=True),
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
            requested_device=cfg.device,
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": _suite_meta(include_randomize=False),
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

    run_g6_mode = (
        only_experiment == "exp_g6"
        or (
            _should_run("exp_g", cfg.baseline_stability.enabled)
            and cfg.baseline_stability.mode == "residency_ablation"
        )
    )
    if run_g6_mode:
        from vision_bench.benchmarks.exp_g_stability import run_experiment_g6_residency_ablation
        from vision_bench.io_utils import write_csv_canonical

        def _write_exp_g6_companions(
            payload: dict[str, Any], out_root: Path, run_dir: Path
        ) -> list[tuple[str, Path, Path | None]]:
            extra: list[tuple[str, Path, Path | None]] = []
            telemetry_bundle: dict[str, Any] = {
                "experiment": "exp_g6_isolated_residency",
                "isolated_residency": [],
            }
            trial_rows: list[dict[str, Any]] = []
            batch_rows: list[dict[str, Any]] = []

            for prun in payload.get("process_runs", []):
                samples = prun.pop("telemetry_samples", [])
                telemetry_bundle["isolated_residency"].append(
                    {
                        "session_id": prun["session_id"],
                        "block_id": prun["block_id"],
                        "position_in_block": prun["position_in_block"],
                        "condition": prun["condition"],
                        "pid": prun["pid"],
                        "model": prun["model"],
                        "batch_size": prun["batch_size"],
                        "telemetry_summary": prun.get("telemetry_summary"),
                        "telemetry_completeness": prun.get("telemetry_completeness"),
                        "samples": samples,
                    }
                )
                for tr in prun.get("trials", []):
                    tel = tr.get("telemetry") or {}
                    trial_rows.append(
                        {
                            "session_id": tr.get("session_id"),
                            "block_id": tr.get("block_id"),
                            "position_in_block": tr.get("position_in_block"),
                            "pid": tr.get("pid"),
                            "model": tr.get("model"),
                            "batch_size": tr.get("batch_size"),
                            "condition": tr.get("condition"),
                            "trial_index": tr.get("trial_index"),
                            "elapsed_s": tr.get("elapsed_s"),
                            "timing_mode": tr.get("timing_mode"),
                            "latency_ms": tr.get("latency_ms"),
                            "t2_whole_pass_cuda_event_ms": tr.get("t2_whole_pass_cuda_event_ms"),
                            "t3_sync_wall_clock_ms": tr.get("t3_sync_wall_clock_ms"),
                            "host_overhead_t3_minus_t2_ms": tr.get("host_overhead_t3_minus_t2_ms"),
                            "tail_batch_ms": tr.get("tail_batch_ms"),
                            "throughput_ips": tr.get("throughput_ips"),
                            "peak_memory_mb": tr.get("peak_memory_mb"),
                            "peak_reserved_mb": tr.get("peak_reserved_mb"),
                            "sm_clock_mhz_mean": tel.get("sm_clock_mhz_mean"),
                            "temperature_c_mean": tel.get("temperature_c_mean"),
                            "power_draw_w_mean": tel.get("power_draw_w_mean"),
                            "vram_used_mb_max": tel.get("vram_used_mb_max"),
                            "telemetry_num_samples": tel.get("num_samples"),
                            "telemetry_coverage_quality": tel.get("coverage_quality"),
                        }
                    )
                    for b_idx, (b_sz, b_ms) in enumerate(
                        zip(tr.get("batch_sizes", []), tr.get("per_batch_ms", []), strict=False)
                    ):
                        batch_rows.append(
                            {
                                "session_id": tr.get("session_id"),
                                "block_id": tr.get("block_id"),
                                "condition": tr.get("condition"),
                                "pid": tr.get("pid"),
                                "trial_index": tr.get("trial_index"),
                                "batch_index": b_idx,
                                "actual_batch_size": b_sz,
                                "batch_latency_ms": b_ms,
                            }
                        )

            for role, fname, obj in [
                ("telemetry_samples_json", "exp_g6_telemetry_samples.json", telemetry_bundle),
                ("regression_checks_json", "exp_g6_regression_checks.json", payload.get("regression_audit", {})),
            ]:
                rp = run_dir / fname
                tp = out_root / fname
                _write_json(rp, obj)
                tp.write_bytes(rp.read_bytes())
                extra.append((role, tp, rp))

            if trial_rows:
                rp = run_dir / "exp_g6_trial_measurements.csv"
                tp = out_root / "exp_g6_trial_measurements.csv"
                write_csv_canonical(rp, trial_rows)
                tp.write_bytes(rp.read_bytes())
                extra.append(("trial_measurements_csv", tp, rp))
            if batch_rows:
                rp = run_dir / "exp_g6_per_batch_measurements.csv"
                tp = out_root / "exp_g6_per_batch_measurements.csv"
                write_csv_canonical(rp, batch_rows)
                tp.write_bytes(rp.read_bytes())
                extra.append(("per_batch_measurements_csv", tp, rp))
            return extra

        logger.info("=== Running Experiment G6: Isolated-Process Memory Residency Ablation ===")
        _execute_tracked_experiment(
            output_dir=output_dir,
            suite_name=cfg.name,
            experiment_name="exp_g6_isolated_residency",
            json_filename="exp_g6_isolated_residency.json",
            csv_filename="exp_g6_isolated_residency.csv",
            device_str=str(device),
            requested_device=cfg.device,
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": _suite_meta(include_randomize=True),
                "baseline_stability": asdict(cfg.baseline_stability),
            },
            measurement_protocol={
                "mode": "residency_ablation",
                "num_blocks": cfg.baseline_stability.residency_ablation_blocks,
                "trials_per_process": cfg.baseline_stability.residency_trials_per_process,
                "warmup_passes": max(2, cfg.baseline_stability.warmup_passes),
                "use_subprocesses": cfg.baseline_stability.residency_use_subprocesses,
                "telemetry_enabled": cfg.baseline_stability.telemetry_enabled,
                "telemetry_interval_ms": cfg.baseline_stability.telemetry_interval_ms,
                "primary_batch_size": cfg.baseline_stability.primary_batch_size,
            },
            models=[cfg.baseline_stability.primary_model],
            dataset=cfg.baseline_stability.dataset,
            precision_modes=["fp32", "fp16_cast"],
            run_fn=lambda: run_experiment_g6_residency_ablation(
                cfg=cfg.baseline_stability,
                device=device,
                data_dir=data_dir,
                seed=cfg.seed,
                pretrained=cfg.pretrained,
            ),
            extra_artifacts_fn=_write_exp_g6_companions,
        )

    elif _should_run("exp_g", cfg.baseline_stability.enabled):
        from vision_bench.benchmarks.exp_g_stability import run_experiment_g
        from vision_bench.io_utils import write_csv_canonical

        def _write_exp_g_companions(
            payload: dict[str, Any], out_root: Path, run_dir: Path
        ) -> list[tuple[str, Path, Path | None]]:
            extra: list[tuple[str, Path, Path | None]] = []

            # 1. Extract high-frequency raw telemetry samples from ALL telemetry-enabled phases
            telemetry_bundle: dict[str, Any] = {
                "experiment": "exp_g_baseline_stability",
                "primary_sessions": [],
                "control_sessions": {},
                "process_isolation": [],
                "timing_methodology": None,
                "workload_history": None,
                "adaptive_reevaluation": {},
            }
            for sess in payload.get("primary_sessions", []):
                samples = sess.pop("telemetry_samples", [])
                telemetry_bundle["primary_sessions"].append(
                    {
                        "session_id": sess["session_id"],
                        "pid": sess.get("pid"),
                        "model": sess["model"],
                        "batch_size": sess["batch_size"],
                        "telemetry_summary": sess.get("telemetry_summary"),
                        "telemetry_completeness": sess.get("telemetry_completeness"),
                        "samples": samples,
                    }
                )
            for cm, slist in payload.get("control_sessions", {}).items():
                telemetry_bundle["control_sessions"][cm] = []
                for sess in slist:
                    samples = sess.pop("telemetry_samples", [])
                    telemetry_bundle["control_sessions"][cm].append(
                        {
                            "session_id": sess["session_id"],
                            "pid": sess.get("pid"),
                            "telemetry_summary": sess.get("telemetry_summary"),
                            "telemetry_completeness": sess.get("telemetry_completeness"),
                            "samples": samples,
                        }
                    )
            if isinstance(payload.get("process_isolation"), dict):
                for sess in payload["process_isolation"].get("sessions", []):
                    samples = sess.pop("telemetry_samples", [])
                    telemetry_bundle["process_isolation"].append(
                        {
                            "session_id": sess["session_id"],
                            "pid": sess.get("pid"),
                            "conditions": sess.get("active_conditions"),
                            "telemetry_summary": sess.get("telemetry_summary"),
                            "telemetry_completeness": sess.get("telemetry_completeness"),
                            "samples": samples,
                        }
                    )
            if isinstance(payload.get("timing_methodology"), dict):
                tm_obj = payload["timing_methodology"]
                tm_samples = tm_obj.pop("telemetry_samples", [])
                telemetry_bundle["timing_methodology"] = {
                    "telemetry_summary": tm_obj.get("telemetry_summary"),
                    "telemetry_completeness": tm_obj.get("telemetry_completeness"),
                    "samples": tm_samples,
                }
            if isinstance(payload.get("workload_history"), dict):
                wh_obj = payload["workload_history"]
                wh_samples = wh_obj.pop("telemetry_samples", [])
                telemetry_bundle["workload_history"] = {
                    "telemetry_summary": wh_obj.get("telemetry_summary"),
                    "telemetry_completeness": wh_obj.get("telemetry_completeness"),
                    "samples": wh_samples,
                }
            for rm, rd in payload.get("adaptive_reevaluation", {}).items():
                telemetry_bundle["adaptive_reevaluation"][rm] = []
                for sess in rd.get("sessions", []):
                    samples = sess.pop("telemetry_samples", [])
                    telemetry_bundle["adaptive_reevaluation"][rm].append(
                        {
                            "session_id": sess["session_id"],
                            "pid": sess.get("pid"),
                            "telemetry_summary": sess.get("telemetry_summary"),
                            "telemetry_completeness": sess.get("telemetry_completeness"),
                            "samples": samples,
                        }
                    )

            for role, fname, obj in [
                ("telemetry_samples_json", "exp_g_telemetry_samples.json", telemetry_bundle),
                (
                    "regression_checks_json",
                    "exp_g_regression_checks.json",
                    {
                        "primary": payload.get("primary_analysis", {}).get("regression_audit"),
                        "controls": {
                            cm: ca.get("regression_audit")
                            for cm, ca in payload.get("control_analyses", {}).items()
                        },
                        "adaptive_reevaluation": payload.get("adaptive_stability_audits", {}),
                    },
                ),
            ]:
                rp = run_dir / fname
                tp = out_root / fname
                _write_json(rp, obj)
                tp.write_bytes(rp.read_bytes())
                extra.append((role, tp, rp))

            if payload.get("operator_profiling") is not None:
                rp = run_dir / "exp_g_profiler_summary.json"
                tp = out_root / "exp_g_profiler_summary.json"
                _write_json(rp, payload["operator_profiling"])
                tp.write_bytes(rp.read_bytes())
                extra.append(("profiler_summary_json", tp, rp))

            # 2. Trial-level and per-batch CSVs
            trial_rows: list[dict[str, Any]] = []
            batch_rows: list[dict[str, Any]] = []
            all_sess = list(payload.get("primary_sessions", []))
            for slist in payload.get("control_sessions", {}).values():
                all_sess.extend(slist)
            if not all_sess:
                for rd in payload.get("adaptive_reevaluation", {}).values():
                    all_sess.extend(rd.get("sessions", []))
            for sess in all_sess:
                for tr in sess.get("trials", []):
                    tel = tr.get("telemetry") or {}
                    trial_rows.append(
                        {
                            "session_id": tr.get("session_id"),
                            "pid": tr.get("pid"),
                            "model": tr.get("model"),
                            "batch_size": tr.get("batch_size"),
                            "condition": tr.get("condition") or tr.get("policy"),
                            "trial_index": tr.get("trial_index"),
                            "execution_position": tr.get("execution_position"),
                            "elapsed_s": tr.get("elapsed_s"),
                            "timing_mode": tr.get("timing_mode"),
                            "latency_ms": tr.get("latency_ms"),
                            "t2_whole_pass_cuda_event_ms": tr.get("t2_whole_pass_cuda_event_ms"),
                            "t3_sync_wall_clock_ms": tr.get("t3_sync_wall_clock_ms"),
                            "tail_batch_ms": tr.get("tail_batch_ms"),
                            "throughput_ips": tr.get("throughput_ips"),
                            "peak_memory_mb": tr.get("peak_memory_mb"),
                            "peak_reserved_mb": tr.get("peak_reserved_mb"),
                            "sm_clock_mhz_mean": tel.get("sm_clock_mhz_mean"),
                            "temperature_c_mean": tel.get("temperature_c_mean"),
                            "power_draw_w_mean": tel.get("power_draw_w_mean"),
                            "gpu_utilization_pct_mean": tel.get("gpu_utilization_pct_mean"),
                            "telemetry_num_samples": tel.get("num_samples"),
                        }
                    )
                    for b_idx, (b_sz, b_ms) in enumerate(
                        zip(tr.get("batch_sizes", []), tr.get("per_batch_ms", []), strict=False)
                    ):
                        batch_rows.append(
                            {
                                "session_id": tr.get("session_id"),
                                "model": tr.get("model"),
                                "batch_size_nominal": tr.get("batch_size"),
                                "condition": tr.get("condition") or tr.get("policy"),
                                "trial_index": tr.get("trial_index"),
                                "batch_index": b_idx,
                                "actual_batch_size": b_sz,
                                "batch_latency_ms": b_ms,
                            }
                        )

            if trial_rows:
                rp = run_dir / "exp_g_trial_measurements.csv"
                tp = out_root / "exp_g_trial_measurements.csv"
                write_csv_canonical(rp, trial_rows)
                tp.write_bytes(rp.read_bytes())
                extra.append(("trial_measurements_csv", tp, rp))
            if batch_rows:
                rp = run_dir / "exp_g_per_batch_measurements.csv"
                tp = out_root / "exp_g_per_batch_measurements.csv"
                write_csv_canonical(rp, batch_rows)
                tp.write_bytes(rp.read_bytes())
                extra.append(("per_batch_measurements_csv", tp, rp))
            return extra

        logger.info("=== Running Experiment G: GPU Telemetry & FP32 Baseline Stability ===")
        _execute_tracked_experiment(
            output_dir=output_dir,
            suite_name=cfg.name,
            experiment_name="exp_g_baseline_stability",
            json_filename="exp_g_baseline_stability.json",
            csv_filename="exp_g_baseline_stability.csv",
            device_str=str(device),
            requested_device=cfg.device,
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": _suite_meta(include_randomize=True),
                "baseline_stability": asdict(cfg.baseline_stability),
            },
            measurement_protocol={
                "mode": cfg.baseline_stability.mode,
                "num_sessions": cfg.baseline_stability.num_sessions,
                "trials_per_session": cfg.baseline_stability.trials_per_session,
                "warmup_passes": cfg.baseline_stability.warmup_passes,
                "telemetry_enabled": cfg.baseline_stability.telemetry_enabled,
                "telemetry_interval_ms": cfg.baseline_stability.telemetry_interval_ms,
                "primary_batch_size": cfg.baseline_stability.primary_batch_size,
            },
            models=[cfg.baseline_stability.primary_model, *cfg.baseline_stability.control_models],
            dataset=cfg.baseline_stability.dataset,
            precision_modes=["fp32", "fp16_amp", "bf16_amp", "fp16_cast", "bf16_cast"],
            run_fn=lambda: run_experiment_g(
                cfg=cfg.baseline_stability,
                device=device,
                data_dir=data_dir,
                seed=cfg.seed,
                pretrained=cfg.pretrained,
            ),
            extra_artifacts_fn=_write_exp_g_companions,
        )

    if _should_run("exp_h", cfg.linux_compile.enabled):
        from vision_bench.benchmarks.exp_h_linux_compile import run_experiment_h
        from vision_bench.io_utils import write_csv_canonical

        def _write_exp_h_companions(
            payload: dict[str, Any], out_root: Path, run_dir: Path
        ) -> list[tuple[str, Path, Path | None]]:
            extra: list[tuple[str, Path, Path | None]] = []
            tel_sessions = payload.pop("telemetry_sessions", [])
            tel_bundle = {
                "experiment": "exp_h_linux_compile",
                "in_container": payload.get("in_container"),
                "container_runtime": payload.get("container_runtime"),
                "triton_version": payload.get("triton_version"),
                "sessions": tel_sessions,
            }
            rp_tel = run_dir / "exp_h_telemetry_samples.json"
            tp_tel = out_root / "exp_h_telemetry_samples.json"
            _write_json(rp_tel, tel_bundle)
            tp_tel.write_bytes(rp_tel.read_bytes())
            extra.append(("telemetry_samples_json", tp_tel, rp_tel))

            trial_rows: list[dict[str, Any]] = []
            for blk in payload.get("blocks", []):
                for tr in blk.get("trials", []):
                    tel = tr.get("telemetry") or {}
                    trial_rows.append(
                        {
                            "block_key": tr.get("block_key"),
                            "model": tr.get("model"),
                            "batch_size": tr.get("batch_size"),
                            "mode": tr.get("mode"),
                            "trial_index": tr.get("trial_index"),
                            "execution_position": tr.get("execution_position"),
                            "elapsed_s": tr.get("elapsed_s"),
                            "latency_ms": tr.get("latency_ms"),
                            "t2_whole_pass_cuda_event_ms": tr.get("t2_whole_pass_cuda_event_ms"),
                            "t3_sync_wall_clock_ms": tr.get("t3_sync_wall_clock_ms"),
                            "host_overhead_t3_minus_t2_ms": tr.get("host_overhead_t3_minus_t2_ms"),
                            "throughput_ips": tr.get("throughput_ips"),
                            "peak_memory_mb": tr.get("peak_memory_mb"),
                            "peak_reserved_mb": tr.get("peak_reserved_mb"),
                            "sm_clock_mhz_mean": tel.get("sm_clock_mhz_mean"),
                            "temperature_c_mean": tel.get("temperature_c_mean"),
                            "power_draw_w_mean": tel.get("power_draw_w_mean"),
                            "telemetry_num_samples": tel.get("num_samples"),
                        }
                    )
            if trial_rows:
                rp_tr = run_dir / "exp_h_trial_measurements.csv"
                tp_tr = out_root / "exp_h_trial_measurements.csv"
                write_csv_canonical(rp_tr, trial_rows)
                tp_tr.write_bytes(rp_tr.read_bytes())
                extra.append(("trial_measurements_csv", tp_tr, rp_tr))
            return extra

        logger.info("=== Running Experiment H: Linux Container & Native Triton torch.compile ===")
        _execute_tracked_experiment(
            output_dir=output_dir,
            suite_name=cfg.name,
            experiment_name="exp_h_linux_compile",
            json_filename="exp_h_linux_compile.json",
            csv_filename="exp_h_linux_compile.csv",
            requested_device=cfg.device,
            device_str=str(device),
            seed=cfg.seed,
            env=env_report,
            resolved_config={
                "suite": _suite_meta(include_randomize=True),
                "linux_compile": asdict(cfg.linux_compile),
            },
            measurement_protocol={
                "batch_sizes": list(cfg.linux_compile.batch_sizes),
                "modes": list(cfg.linux_compile.modes),
                "warmup_passes": cfg.linux_compile.warmup_passes,
                "num_trials": cfg.linux_compile.num_trials,
                "telemetry_enabled": cfg.linux_compile.telemetry_enabled,
                "telemetry_interval_ms": cfg.linux_compile.telemetry_interval_ms,
            },
            models=list(cfg.linux_compile.models),
            dataset=cfg.linux_compile.dataset,
            precision_modes=list(cfg.linux_compile.modes),
            run_fn=lambda: run_experiment_h(
                cfg=cfg.linux_compile,
                device=device,
                data_dir=data_dir,
                seed=cfg.seed,
                pretrained=cfg.pretrained,
            ),
            extra_artifacts_fn=_write_exp_h_companions,
        )

    logger.info("Benchmark suite completed. Results written to %s", output_dir)
    return output_dir
