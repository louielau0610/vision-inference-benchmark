"""End-to-end CLI smoke test for doctor, quickstart run, and report/figure generation."""

from __future__ import annotations

from pathlib import Path

from vision_bench.cli import main


def test_cli_doctor_and_end_to_end_quickstart_cpu(tmp_path: Path) -> None:
    env_json = tmp_path / "doctor.json"
    assert main(["doctor", "--json-out", str(env_json)]) == 0
    assert env_json.exists()

    cfg_path = tmp_path / "mini.yaml"
    out_dir = tmp_path / "results_mini"
    cfg_path.write_text(
        f"""
name: mini_ci
seed: 42
device: cpu
pretrained: false
allow_tf32: false
randomize_order: true
output_dir: {out_dir.as_posix()}
data_dir: {(tmp_path / "data").as_posix()}
cache_dir: {(tmp_path / "cache").as_posix()}

batch_scaling:
  enabled: true
  models: [mobilenet_v3_large]
  batch_sizes: [1, 2]
  precisions: [fp32]
  warmup_iters: 1
  timed_iters: 2
  num_trials: 3
  include_e2e_transfer: false

precision_reliability:
  enabled: true
  models: [mobilenet_v3_large]
  precisions: [fp32, int8_dynamic]
  dataset: synthetic
  max_samples: 6
  batch_size: 4

region_batching:
  enabled: true
  models: [mobilenet_v3_large]
  strategies: [sequential, cross_image, dynamic_microbatch]
  regions_per_image: [1, 2]
  num_images: 2
  max_batch_size: 4
  precision: fp32
  warmup_trials: 1
  num_trials: 2
  dataset: synthetic_regions

backend_comparison:
  enabled: true
  models: [mobilenet_v3_large]
  backends: [pytorch_eager, onnxruntime, tensorrt]
  batch_sizes: [1, 2]
  precisions: [fp32]
  warmup_iters: 1
  timed_iters: 2
  num_trials: 2
  strict_no_cpu_fallback: true

profiling:
  enabled: true
  model: mobilenet_v3_large
  num_images: 2
  regions_per_image: 2
  max_batch_size: 4
  precision: fp32
  warmup_trials: 1
  num_trials: 2
  export_chrome_trace: false
""",
        encoding="utf-8",
    )

    assert main(["run", "--config", str(cfg_path)]) == 0
    assert (out_dir / "environment.json").exists()
    assert (out_dir / "exp_a_batch_scaling.json").exists()
    assert (out_dir / "exp_a_batch_scaling.csv").exists()
    assert (out_dir / "exp_b_precision_reliability.json").exists()
    assert (out_dir / "exp_c_region_batching.json").exists()
    assert (out_dir / "exp_d_backend_comparison.json").exists()
    assert (out_dir / "exp_e_profiling.json").exists()

    figs_dir = tmp_path / "figs"
    assert main(["report", "--input", str(out_dir), "--figures-dir", str(figs_dir)]) == 0
    assert (out_dir / "report.md").exists()
    assert (figs_dir / "system_architecture.svg").exists()
    assert (figs_dir / "system_architecture.png").exists()
    assert (figs_dir / "fig1_throughput_vs_batch_size.svg").exists()
    assert (figs_dir / "fig6_region_batching.png").exists()
