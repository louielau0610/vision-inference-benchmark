"""CPU & mock integration tests for Experiment G (FP32 baseline stability, timing, provenance, report)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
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
from vision_bench.provenance import (
    ARRAY_FINGERPRINT_FORMAT_V2,
    LEGACY_G6_LOGITS_FINGERPRINT_FORMAT,
    classify_logits_fingerprint,
    fingerprint_ndarray,
    validate_suite_manifest,
)
from vision_bench.telemetry import audit_trial_telemetry_alignment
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
    assert payload["adaptive_reevaluation"]["vit_b_16"]["comparability_valid"] is True
    assert payload["adaptive_reevaluation"]["vit_b_16"]["pooled_estimates_status"] == "valid"
    assert payload["adaptive_reevaluation"]["vit_b_16"]["reliability_consistency"]["status"] == "CONSISTENT"
    assert "adaptive_speedup_ci95" in payload["adaptive_reevaluation"]["vit_b_16"]
    assert "per_session_reliability_250" in payload["adaptive_reevaluation"]["vit_b_16"]
    assert payload["timing_methodology"]["same_pass_wall_minus_cuda_event_ms"] is not None
    assert payload["timing_methodology"]["cross_trial_t3_minus_t2_comparison"] is not None

    # Verify ALL telemetry-enabled phases preserved raw samples AND finalized windows match raw samples 100%
    tel_bundle = json.loads((out_dir / "exp_g_telemetry_samples.json").read_text(encoding="utf-8"))
    assert len(tel_bundle["primary_sessions"]) == 2
    assert len(tel_bundle["timing_methodology"]["samples"]) >= 2
    assert len(tel_bundle["workload_history"]["samples"]) >= 2
    assert len(tel_bundle["adaptive_reevaluation"]["vit_b_16"]) == 2
    assert len(tel_bundle["adaptive_reevaluation"]["vit_b_16"][0]["samples"]) >= 2

    for sess, tel_entry in zip(payload["primary_sessions"], tel_bundle["primary_sessions"], strict=True):
        al = audit_trial_telemetry_alignment(sess["trials"], tel_entry["samples"], interval_ms=5.0)
        assert al["all_aligned"] is True, al["mismatches"]
    al_tm = audit_trial_telemetry_alignment(
        payload["timing_methodology"]["trials"], tel_bundle["timing_methodology"]["samples"], interval_ms=5.0
    )
    assert al_tm["all_aligned"] is True, al_tm["mismatches"]
    al_wh = audit_trial_telemetry_alignment(
        payload["workload_history"]["trials"], tel_bundle["workload_history"]["samples"], interval_ms=5.0
    )
    assert al_wh["all_aligned"] is True, al_wh["mismatches"]
    for sess, tel_entry in zip(
        payload["adaptive_reevaluation"]["vit_b_16"]["sessions"],
        tel_bundle["adaptive_reevaluation"]["vit_b_16"],
        strict=True,
    ):
        al_ad = audit_trial_telemetry_alignment(sess["trials"], tel_entry["samples"], interval_ms=5.0)
        assert al_ad["all_aligned"] is True, al_ad["mismatches"]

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

    # Verify Phase 2.2 full-array SHA-256 logits fingerprint and finalized telemetry alignment on every G6 run
    for run, tel_entry in zip(g6_payload["process_runs"], tel_g6["isolated_residency"], strict=True):
        assert run["logits_fingerprint_format"] == ARRAY_FINGERPRINT_FORMAT_V2
        assert len(run["logits_fingerprint"]) == 64
        assert run["logits_shape"] == [10, 10]
        assert run["logits_dtype"] == "float32"
        cls_info = classify_logits_fingerprint(run)
        assert cls_info["is_full_array_sha256"] is True
        assert cls_info["is_legacy_prefix"] is False
        al = audit_trial_telemetry_alignment(run["trials"], tel_entry["samples"], interval_ms=5.0)
        assert al["all_aligned"] is True, al["mismatches"]
    # All 8 identical FP32 runs produce the exact same full-array SHA-256 digest
    assert len({r["logits_fingerprint"] for r in g6_payload["process_runs"]}) == 1

    report_path, figs = generate_all_reports_and_figures(out_dir, figures_dir=tmp_path / "figs_g6")
    assert "## Experiment G6 —" in report_path.read_text(encoding="utf-8")
    fig_names = {p.name for p in figs}
    assert "fig21_isolated_residency_ablation.png" in fig_names
    assert "fig21_isolated_residency_ablation.svg" in fig_names


def test_full_array_sha256_logits_fingerprint_sensitivity_and_legacy_classification() -> None:
    """Verify full-array SHA-256 catches last-element, shape, dtype changes and classifies legacy 16-hex format."""
    rng = np.random.default_rng(42)
    arr = rng.standard_normal((250, 1000)).astype(np.float32)
    fp_base = fingerprint_ndarray(arr)
    assert len(fp_base) == 64
    assert fp_base == fingerprint_ndarray(arr.copy())

    # 1. Modifying ONLY the very last element (far beyond the old 32-byte / 8-float32 prefix) MUST alter digest
    arr_last = arr.copy()
    arr_last[-1, -1] += np.float32(1e-5)
    assert fingerprint_ndarray(arr_last) != fp_base

    # 2. Modifying a single interior element beyond byte 32 MUST alter digest
    arr_mid = arr.copy()
    arr_mid[125, 500] -= np.float32(1e-4)
    assert fingerprint_ndarray(arr_mid) != fp_base

    # 3. Shape change with identical flat bytes MUST alter digest
    small = np.arange(6, dtype=np.float32)
    assert fingerprint_ndarray(small.reshape(2, 3)) != fingerprint_ndarray(small.reshape(3, 2))

    # 4. Dtype change with identical logical values MUST alter digest
    assert fingerprint_ndarray(small.astype(np.float32)) != fingerprint_ndarray(small.astype(np.float64))

    # 5. Non-contiguous view matches its C-contiguous materialization; big-endian matches little-endian
    non_contig = arr[::2, ::3].T
    assert not non_contig.flags["C_CONTIGUOUS"]
    assert fingerprint_ndarray(non_contig) == fingerprint_ndarray(np.ascontiguousarray(non_contig))
    assert fingerprint_ndarray(small.astype(">f4")) == fingerprint_ndarray(small.astype("<f4"))

    # 6. Format classification explicitly separates v2 full-array vs. legacy 32-byte prefix
    v2_info = classify_logits_fingerprint(
        {"logits_fingerprint": fp_base, "logits_fingerprint_format": ARRAY_FINGERPRINT_FORMAT_V2}
    )
    assert v2_info["is_full_array_sha256"] is True
    assert v2_info["format"] == ARRAY_FINGERPRINT_FORMAT_V2

    legacy_info = classify_logits_fingerprint({"logits_fingerprint": "64204c9c6b73bb56"})
    assert legacy_info["is_full_array_sha256"] is False
    assert legacy_info["is_legacy_prefix"] is True
    assert legacy_info["format"] == LEGACY_G6_LOGITS_FINGERPRINT_FORMAT
    assert "first 32 raw bytes" in legacy_info["note"]

    # Confirm historical G6 committed artifact retains untouched legacy fingerprint classified transparently
    hist_g6 = REPO_ROOT / "results" / "baseline_stability_g6" / "exp_g6_isolated_residency.json"
    if hist_g6.exists():
        g6_hist_payload = json.loads(hist_g6.read_text(encoding="utf-8"))
        for run in g6_hist_payload["process_runs"]:
            info = classify_logits_fingerprint(run)
            assert info["is_legacy_prefix"] is True
            assert info["format"] == LEGACY_G6_LOGITS_FINGERPRINT_FORMAT
            # Runtime full-array comparison still confirmed exact bitwise equality
            assert run["parity_vs_r0"]["exact_bitwise_equal"] is True
            assert run["parity_vs_r0"]["max_abs_logit_diff"] == pytest.approx(0.0)


def test_adaptive_reeval_only_mode_cpu_smoke_per_session_provenance_and_figure20(tmp_path: Path) -> None:
    """Verify adaptive_reeval_only mode records full per-session metadata, passes comparability, and renders Fig 20."""
    real_cfg = load_config(REPO_ROOT / "configs/adaptive_reeval_verified.yaml")
    assert real_cfg.baseline_stability.mode == "adaptive_reeval_only"
    assert real_cfg.output_dir == "results/adaptive_reeval_verified"
    assert real_cfg.baseline_stability.expected_timing_subset_fingerprint == "b5c2a9a9694fba17"

    out_dir = tmp_path / "adaptive_reeval_smoke"
    cfg_path = tmp_path / "adaptive_reeval_smoke.yaml"
    cfg_path.write_text(
        f"""
name: adaptive_reeval_smoke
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
  mode: adaptive_reeval_only
  primary_model: vit_b_16
  control_models: [resnet50]
  primary_batch_size: 4
  dataset: synthetic
  max_samples: 30
  timing_max_samples: 10
  num_sessions: 2
  trials_per_session: 3
  warmup_passes: 1
  telemetry_enabled: true
  telemetry_backend: mock
  telemetry_interval_ms: 5.0
  run_process_isolation: false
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

    audit = validate_suite_manifest(out_dir)
    assert audit.is_valid is True, audit.errors
    assert audit.experiments_audited == ["exp_g_baseline_stability"]

    payload = json.loads((out_dir / "exp_g_baseline_stability.json").read_text(encoding="utf-8"))
    assert payload["mode"] == "adaptive_reeval_only"
    for rm in ("vit_b_16", "resnet50"):
        rd = payload["adaptive_reevaluation"][rm]
        assert rd["comparability_valid"] is True
        assert rd["comparability_status"] == "PASS"
        assert len(rd["per_session_summaries"]) == 2
        assert len(rd["sessions"]) == 2
        assert rd["adaptive_speedup_ci95"] is not None
        stab = rd["fp32_stability_audit"]
        assert stab["comparability_valid"] is True
        chk_map = {c["check_name"]: c["status"] for c in stab["checks"]}
        assert chk_map["execution_configuration_consistency"] == "PASS"
        assert chk_map["numerical_parity"] == "PASS"
        assert chk_map["cross_session_stability"] in {"PASS", "WARN", "FAIL"}

    report_path, figs = generate_all_reports_and_figures(out_dir, figures_dir=out_dir / "figures")
    assert report_path.exists()
    rep_txt = report_path.read_text(encoding="utf-8")
    assert "Per-Session Adaptive Re-evaluation Breakdown" in rep_txt
    fig_names = {p.name for p in figs}
    assert "fig20_adaptive_controlled_reeval.png" in fig_names
    assert "fig20_adaptive_controlled_reeval.svg" in fig_names

