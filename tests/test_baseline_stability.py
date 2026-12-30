"""CPU & mock integration tests for Experiment G (FP32 baseline stability, timing, provenance, report)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
import torch.nn as nn

from vision_bench.benchmarks.exp_g_stability import (
    _balanced_block_schedule,
    run_pass_three_timings,
)
from vision_bench.benchmarks.runner import run_benchmark_suite
from vision_bench.cli import main as cli_main
from vision_bench.config import load_config
from vision_bench.io_utils import detect_line_endings
from vision_bench.models.registry import LoadedModel, ModelSpec
from vision_bench.provenance import validate_suite_manifest
from vision_bench.visualization.plots import generate_all_reports_and_figures

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_baseline_stability_yaml_parses_and_cli_dispatches(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs/baseline_stability.yaml")
    assert cfg.baseline_stability.enabled is True
    assert cfg.baseline_stability.primary_model == "vit_b_16"
    assert cfg.baseline_stability.primary_batch_size == 32
    assert cfg.output_dir == "results/baseline_stability"

    captured: dict[str, Any] = {}

    def _fake_runner(c: Any, only_experiment: str | None = None) -> Path:
        captured["cfg"] = c
        captured["only_experiment"] = only_experiment
        return Path(c.output_dir)

    with patch("vision_bench.benchmarks.runner.run_benchmark_suite", side_effect=_fake_runner):
        rc = cli_main(
            [
                "stability",
                "--config",
                str(REPO_ROOT / "configs/baseline_stability.yaml"),
                "--device",
                "cpu",
                "--output-dir",
                str(tmp_path / "out dir"),
                "--data-dir",
                str(tmp_path / "data dir"),
            ]
        )
    assert rc == 0
    assert captured["only_experiment"] == "exp_g"
    assert captured["cfg"].device == "cpu"
    assert Path(captured["cfg"].output_dir) == tmp_path / "out dir"
    assert Path(captured["cfg"].data_dir) == tmp_path / "data dir"


def test_balanced_block_schedule_covers_positions_evenly() -> None:
    conds = ["G0", "G1", "G2", "G3"]
    sched = _balanced_block_schedule(conds, num_trials=8, seed=42)
    assert len(sched) == 8
    for block in sched:
        assert sorted(block) == conds
    # First 4 blocks form a Latin rotation: every condition occupies every position 0..3 once
    pos_counts = {c: [0, 0, 0, 0] for c in conds}
    for block in sched[:4]:
        for pos, c in enumerate(block):
            pos_counts[c][pos] += 1
    for c in conds:
        assert pos_counts[c] == [1, 1, 1, 1]


def test_three_timing_modes_record_tail_batch_and_logits_cpu() -> None:
    model = torch.nn.Linear(8, 4).eval()
    batches = [torch.randn(4, 8), torch.randn(4, 8), torch.randn(2, 8)]  # Tail batch = 2

    logits_seen = []
    for mode in ("T1_per_batch_cuda_event", "T2_whole_pass_cuda_event", "T3_sync_wall_clock"):
        rec, lg = run_pass_three_timings(
            model,
            batches,
            torch.device("cpu"),
            timing_mode=mode,
            collect_logits=True,
        )
        assert rec["num_samples"] == 10
        assert rec["num_batches"] == 3
        assert rec["last_batch_size"] == 2
        assert len(rec["per_batch_ms"]) == 3
        assert rec["tail_batch_ms"] is not None
        assert rec["latency_ms"] >= 0.0
        assert lg is not None and lg.shape == (10, 4)
        logits_seen.append(lg)
    assert torch.allclose(torch.from_numpy(logits_seen[0]), torch.from_numpy(logits_seen[1]))


def _tiny_loaded_model(name: str = "vit_b_16", device: str | torch.device = "cpu") -> LoadedModel:
    torch.manual_seed(42)
    net = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 10),
    ).eval().to(torch.device(device))
    for p in net.parameters():
        p.requires_grad_(False)
    spec = ModelSpec(
        name=name,
        family="vit",
        weights_name="tiny_smoke_v1",
        input_size=32,
        resize_size=32,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        num_classes=10,
    )
    return LoadedModel(
        spec=spec,
        model=net,
        pretrained=False,
        weights_version="tiny_smoke_v1",
        num_parameters=sum(p.numel() for p in net.parameters()),
        categories=None,
        preprocess_pil=lambda img: torch.zeros(3, 32, 32),
    )


def test_experiment_g_end_to_end_cpu_smoke_provenance_and_figures(tmp_path: Path) -> None:
    out_dir = tmp_path / "stability_smoke"
    cfg_path = tmp_path / "smoke_g.yaml"
    cfg_path.write_text(
        f"""
name: stability_smoke
seed: 42
device: cpu
pretrained: false
allow_tf32: false
output_dir: {out_dir.as_posix()}
data_dir: {(tmp_path / "data").as_posix()}
cache_dir: {(tmp_path / "cache").as_posix()}

batch_scaling:
  enabled: false
precision_reliability:
  enabled: false
region_batching:
  enabled: false
backend_comparison:
  enabled: false
profiling:
  enabled: false

baseline_stability:
  enabled: true
  mode: smoke
  primary_model: vit_b_16
  control_models: []
  primary_batch_size: 4
  extended_batch_sizes: []
  dataset: synthetic
  max_samples: 30
  calibration_fraction: 0.30
  timing_max_samples: 10
  num_sessions: 2
  trials_per_session: 3
  warmup_passes: 1
  extended_trials: 2
  history_trials: 2
  process_isolation_trials: 2
  telemetry_enabled: true
  telemetry_backend: mock
  telemetry_interval_ms: 5.0
  telemetry_overhead_pairs: 3
  run_workload_history: true
  run_process_isolation: false
  run_timing_comparison: true
  run_operator_profiling: true
  run_adaptive_reevaluation: true
  adaptive_low_precision: bf16_amp
  adaptive_margin_threshold: 0.02
  min_trials_per_condition: 3
""",
        encoding="utf-8",
    )

    with patch(
        "vision_bench.benchmarks.exp_g_stability.load_model",
        side_effect=lambda name, pretrained=False, device="cpu": _tiny_loaded_model(name, device),
    ):
        run_benchmark_suite(load_config(cfg_path), only_experiment="exp_g")

    # 1. Verify unified provenance + SHA-256 + canonical LF across all companion artifacts
    audit = validate_suite_manifest(out_dir)
    assert audit.is_valid is True, audit.errors
    assert audit.experiments_audited == ["exp_g_baseline_stability"]
    assert audit.artifacts_verified >= 7

    for fname in (
        "exp_g_baseline_stability.json",
        "exp_g_baseline_stability.csv",
        "exp_g_trial_measurements.csv",
        "exp_g_per_batch_measurements.csv",
        "exp_g_telemetry_samples.json",
        "exp_g_regression_checks.json",
        "exp_g_profiler_summary.json",
    ):
        p = out_dir / fname
        assert p.exists(), f"Missing companion artifact {fname}"
        assert detect_line_endings(p.read_bytes()) in {"LF", "NONE"}

    payload = json.loads((out_dir / "exp_g_baseline_stability.json").read_text(encoding="utf-8"))
    assert payload["telemetry_overhead"]["backend_name"] == "mock"
    assert payload["telemetry_overhead"]["estimator"] == "ratio_of_means_paired_bootstrap"
    assert payload["primary_analysis"]["regression_audit"]["is_gpu_hardware_verification"] is False
    assert payload["primary_analysis"]["regression_audit"]["comparability_valid"] is True
    assert payload["operator_profiling"]["fp32_identical_attention_backend"] is True
    assert "vit_b_16" in payload["adaptive_reevaluation"]
    assert "adaptive_speedup_ci95" in payload["adaptive_reevaluation"]["vit_b_16"]
    assert "per_session_reliability_250" in payload["adaptive_reevaluation"]["vit_b_16"]
    assert payload["timing_methodology"]["same_pass_wall_minus_cuda_event_ms"] is not None
    assert payload["timing_methodology"]["cross_trial_t3_minus_t2_comparison"] is not None

    # Verify ALL telemetry-enabled phases preserved raw samples in exp_g_telemetry_samples.json
    tel_bundle = json.loads((out_dir / "exp_g_telemetry_samples.json").read_text(encoding="utf-8"))
    assert len(tel_bundle["primary_sessions"]) == 2
    assert len(tel_bundle["timing_methodology"]["samples"]) >= 2
    assert len(tel_bundle["workload_history"]["samples"]) >= 2
    assert len(tel_bundle["adaptive_reevaluation"]["vit_b_16"]) == 2
    assert len(tel_bundle["adaptive_reevaluation"]["vit_b_16"][0]["samples"]) >= 2

    # 2. Formal report + Figures 16-20 render cleanly (standalone without external historical dir)
    report_path, figs = generate_all_reports_and_figures(out_dir, figures_dir=tmp_path / "figs_g")
    assert report_path.name == "report.md"
    rep_txt = report_path.read_text(encoding="utf-8")
    assert "## Experiment G —" in rep_txt
    fig_names = {p.name for p in figs}
    assert "fig16_fp32_baseline_contexts.png" in fig_names
    assert "fig17_gpu_telemetry_timeline.png" in fig_names
    assert "fig18_order_and_cross_session.png" in fig_names
    assert "fig19_timing_methodology_comparison.png" in fig_names
    assert "fig20_adaptive_controlled_reeval.png" in fig_names


def test_experiment_g6_residency_ablation_cpu_smoke_provenance_and_figure21(tmp_path: Path) -> None:
    """Verify G6 YAML parsing, isolated residency ablation, VRAM lifecycle schema, provenance, and Figure 21."""
    real_g6_cfg = load_config(REPO_ROOT / "configs/residency_ablation_g6.yaml")
    assert real_g6_cfg.baseline_stability.mode == "residency_ablation"
    assert real_g6_cfg.output_dir == "results/baseline_stability_g6"
    assert real_g6_cfg.baseline_stability.expected_timing_subset_fingerprint == "b5c2a9a9694fba17"

    out_dir = tmp_path / "g6_smoke"
    cfg_path = tmp_path / "g6_smoke.yaml"
    cfg_path.write_text(
        f"""
name: g6_smoke
seed: 42
device: cpu
pretrained: false
allow_tf32: false
output_dir: {out_dir.as_posix()}
data_dir: {(tmp_path / "data").as_posix()}
cache_dir: {(tmp_path / "cache").as_posix()}

batch_scaling:
  enabled: false
precision_reliability:
  enabled: false
region_batching:
  enabled: false
backend_comparison:
  enabled: false
profiling:
  enabled: false

baseline_stability:
  enabled: true
  mode: residency_ablation
  primary_model: vit_b_16
  control_models: []
  primary_batch_size: 4
  dataset: synthetic
  max_samples: 30
  timing_max_samples: 10
  warmup_passes: 2
  telemetry_enabled: true
  telemetry_backend: mock
  telemetry_interval_ms: 5.0
  residency_ablation_blocks: 2
  residency_trials_per_process: 3
  residency_include_r3_cast_context: true
  residency_use_subprocesses: false
  min_trials_per_condition: 3
""",
        encoding="utf-8",
    )

    with patch(
        "vision_bench.benchmarks.exp_g_stability.load_model",
        side_effect=lambda name, pretrained=False, device="cpu": _tiny_loaded_model(name, device),
    ):
        run_benchmark_suite(load_config(cfg_path), only_experiment="exp_g6")

    audit = validate_suite_manifest(out_dir)
    assert audit.is_valid is True, audit.errors
    assert audit.experiments_audited == ["exp_g6_isolated_residency"]
    assert audit.artifacts_verified >= 6

    g6_payload = json.loads((out_dir / "exp_g6_isolated_residency.json").read_text(encoding="utf-8"))
    assert g6_payload["num_blocks"] == 2
    assert g6_payload["trials_per_process"] == 3
    assert set(g6_payload["conditions"]) == {
        "R0_standalone_fp32",
        "R1_fp32_plus_fp16_model_copy",
        "R2_fp32_plus_inert_tensor",
        "R3_cast_fp16_engine_context",
    }
    for cond in g6_payload["conditions"]:
        assert g6_payload["parity_summary"][cond]["max_abs_logit_diff"] == 0.0
        assert g6_payload["parity_summary"][cond]["exact_bitwise_equal"] is True
    assert "R1_vs_R0" in g6_payload["block_paired_comparisons"]
    assert "R2_vs_R0" in g6_payload["block_paired_comparisons"]
    assert "R1_vs_R2" in g6_payload["block_paired_comparisons"]
    assert "allocator_rounding_note" in g6_payload["residency_vram_matching"]

    tel_g6 = json.loads((out_dir / "exp_g6_telemetry_samples.json").read_text(encoding="utf-8"))
    assert len(tel_g6["isolated_residency"]) == 8  # 2 blocks x 4 conditions
    assert all(len(entry["samples"]) >= 2 for entry in tel_g6["isolated_residency"])

    report_path, figs = generate_all_reports_and_figures(out_dir, figures_dir=tmp_path / "figs_g6")
    assert "## Experiment G6 —" in report_path.read_text(encoding="utf-8")
    fig_names = {p.name for p in figs}
    assert "fig21_isolated_residency_ablation.png" in fig_names
    assert "fig21_isolated_residency_ablation.svg" in fig_names
