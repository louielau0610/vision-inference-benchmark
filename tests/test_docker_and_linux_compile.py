"""CPU & static verification tests for Phase 3 Dockerfiles, compose hygiene, and Experiment H."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from vision_bench.benchmarks.runner import run_benchmark_suite
from vision_bench.cli import main as cli_main
from vision_bench.config import load_config
from vision_bench.env_info import _detect_git_info
from vision_bench.io_utils import detect_line_endings
from vision_bench.models.registry import LoadedModel, ModelSpec
from vision_bench.provenance import validate_suite_manifest
from vision_bench.visualization.plots import generate_all_reports_and_figures

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_model(name: str = "resnet50", device: str | torch.device = "cpu") -> LoadedModel:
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
        family="cnn",
        weights_name="tiny_exp_h_v1",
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
        weights_version="tiny_exp_h_v1",
        num_parameters=sum(p.numel() for p in net.parameters()),
        categories=None,
        preprocess_pil=lambda img: torch.zeros(3, 32, 32),
    )


def test_dockerfiles_compose_and_script_security_hygiene() -> None:
    """Enforce non-root users, pinned base images, LF endings, and read-only historical mounts."""
    for rel in (".dockerignore", "docker/Dockerfile.cpu", "docker/Dockerfile.cuda", "docker-compose.yml", "scripts/run_docker_gpu.sh"):
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing Phase 3 file: {rel}"
        assert detect_line_endings(p.read_bytes()) in {"LF", "NONE"}, f"Non-LF endings in {rel}"

    cpu_df = (REPO_ROOT / "docker/Dockerfile.cpu").read_text(encoding="utf-8")
    cuda_df = (REPO_ROOT / "docker/Dockerfile.cuda").read_text(encoding="utf-8")
    for label, txt in (("Dockerfile.cpu", cpu_df), ("Dockerfile.cuda", cuda_df)):
        assert "USER benchuser" in txt, f"{label} must run as non-root user"
        assert ":latest" not in txt, f"{label} must pin base image versions"
        assert "PYTHONDONTWRITEBYTECODE=1" in txt, label
        assert "ENTRYPOINT [\"vision-bench\"]" in txt, label
    assert "build-essential" in cuda_df  # Required for Linux Triton JIT compilation
    assert "nvidia-ml-py" in cuda_df

    compose_txt = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for hist in ("results/full_gpu", "results/baseline_stability", "results/baseline_stability_g6"):
        assert f"./{hist}:/workspace/{hist}:ro" in compose_txt, f"Historical suite {hist} must be mounted :ro"

    docker_sh = (REPO_ROOT / "scripts/run_docker_gpu.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in docker_sh
    assert "results/full_gpu:/workspace/results/full_gpu:ro" in docker_sh
    assert "VISION_BENCH_GIT_COMMIT" in docker_sh

    bash_bin = shutil.which("bash")
    if bash_bin and not str(bash_bin).lower().endswith("system32\\bash.exe"):
        proc = subprocess.run(
            [bash_bin, "-n", str(REPO_ROOT / "scripts/run_docker_gpu.sh")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        dry = subprocess.run(
            [bash_bin, str(REPO_ROOT / "scripts/run_docker_gpu.sh"), "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry.returncode == 0, dry.stderr
        assert "[DRY-RUN] docker run" in dry.stdout
        assert "--only exp_h" in dry.stdout


def test_env_info_container_git_env_injection_only_when_no_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When .git is absent (e.g. Docker container), VISION_BENCH_GIT_* env vars supply traceable provenance."""
    monkeypatch.setenv("VISION_BENCH_GIT_COMMIT", "deadbeef1234567890abcdef1234567890abcdef")
    monkeypatch.setenv("VISION_BENCH_GIT_DIRTY", "false")
    monkeypatch.setenv("VISION_BENCH_GIT_BRANCH", "feat/linux-docker-reproducibility")

    with patch("vision_bench.env_info.subprocess.check_output", side_effect=FileNotFoundError("no git")):
        sha, dirty, branch, note = _detect_git_info(tmp_path)
    assert sha == "deadbeef1234567890abcdef1234567890abcdef"
    assert dirty is False
    assert branch == "feat/linux-docker-reproducibility"
    assert note == "env_injected_container"


def test_experiment_h_yaml_cli_and_cpu_smoke_provenance_and_figure22(tmp_path: Path) -> None:
    """Verify Experiment H config, CLI --only exp_h, CPU smoke execution, provenance, and Figure 22."""
    real_cfg = load_config(REPO_ROOT / "configs/linux_docker_validation.yaml")
    assert real_cfg.linux_compile.enabled is True
    assert real_cfg.output_dir == "results/linux_docker_validation"
    assert real_cfg.linux_compile.expected_timing_subset_fingerprint == "b5c2a9a9694fba17"

    captured: dict = {}
    with patch(
        "vision_bench.benchmarks.runner.run_benchmark_suite",
        side_effect=lambda c, only_experiment=None: captured.update({"only": only_experiment, "out": c.output_dir}) or Path(c.output_dir),
    ):
        rc = cli_main(
            [
                "run",
                "--config",
                str(REPO_ROOT / "configs/linux_docker_validation.yaml"),
                "--only",
                "exp_h",
                "--output-dir",
                str(tmp_path / "exp_h_cli"),
            ]
        )
    assert rc == 0
    assert captured["only"] == "exp_h"

    out_dir = tmp_path / "exp_h_smoke"
    cfg_path = tmp_path / "exp_h_smoke.yaml"
    cfg_path.write_text(
        f"""
name: exp_h_smoke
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

linux_compile:
  enabled: true
  models:
    - resnet50
  batch_sizes:
    - 4
  dataset: synthetic
  max_samples: 24
  timing_max_samples: 8
  timing_max_samples_b1: 4
  modes:
    - eager_fp32
    - eager_bf16_amp
    - compile_reduce_overhead_bf16_amp
  warmup_passes: 1
  num_trials: 3
  telemetry_enabled: true
  telemetry_backend: mock
  telemetry_interval_ms: 5.0
""",
        encoding="utf-8",
    )

    with patch(
        "vision_bench.benchmarks.exp_h_linux_compile.load_model",
        side_effect=lambda name, pretrained=False, device="cpu": _tiny_model(name, device),
    ):
        run_benchmark_suite(load_config(cfg_path), only_experiment="exp_h")

    audit = validate_suite_manifest(out_dir)
    assert audit.is_valid is True, audit.errors
    assert audit.experiments_audited == ["exp_h_linux_compile"]
    assert audit.artifacts_verified >= 5

    payload = json.loads((out_dir / "exp_h_linux_compile.json").read_text(encoding="utf-8"))
    blk = payload["blocks"][0]
    assert "eager_fp32" in blk["active_modes"]
    assert "eager_bf16_amp" in blk["active_modes"]
    # On CPU, compile_reduce_overhead_bf16_amp MUST record unsupported cleanly (no silent fallback!)
    assert "compile_reduce_overhead_bf16_amp" in blk["unsupported_modes"]
    assert blk["same_pass_wall_minus_cuda_event_ms"] is not None

    tel_h = json.loads((out_dir / "exp_h_telemetry_samples.json").read_text(encoding="utf-8"))
    assert len(tel_h["sessions"]) == 1
    assert len(tel_h["sessions"][0]["samples"]) >= 2

    report_path, figs = generate_all_reports_and_figures(out_dir, figures_dir=tmp_path / "figs_h")
    assert "## Experiment H —" in report_path.read_text(encoding="utf-8")
    fig_names = {p.name for p in figs}
    assert "fig22_linux_docker_triton_compile.png" in fig_names
    assert "fig22_linux_docker_triton_compile.svg" in fig_names


def test_build_mode_runner_does_not_reset_dynamo_between_sibling_modes() -> None:
    """Prevent regression where calling _dynamo.reset() per-mode invalidates prior compiled modes."""
    from vision_bench.benchmarks.exp_h_linux_compile import _build_mode_runner

    loaded = _tiny_model("resnet50", "cpu")
    with (
        patch("torch._dynamo.reset") as mock_reset,
        patch("torch.compile", side_effect=lambda m, **kw: m),
    ):
        _build_mode_runner("compile_default_bf16_amp", loaded, torch.device("cpu"))
        assert mock_reset.call_count == 0
