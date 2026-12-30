"""Parameterized CLI experiment dispatch, --data-dir propagation, and config tests (P0-1, P1-3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from vision_bench.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("subcommand", "config_rel", "expected_only"),
    [
        ("run", "configs/full_gpu.yaml", None),
        ("regions", "configs/regions.yaml", "exp_c"),
        ("profile", "configs/profiling.yaml", "exp_e"),
        ("adaptive", "configs/adaptive.yaml", "exp_f"),
        ("workload", "configs/region_workload.yaml", "exp_f2"),
    ],
)
def test_all_five_experiment_subcommands_dispatch_with_real_parser_and_yaml(
    tmp_path: Path,
    subcommand: str,
    config_rel: str,
    expected_only: str | None,
) -> None:
    """Exercises real argparse + real YAML loader across all 5 commands, including paths with spaces."""
    out_with_spaces = tmp_path / "out dir with spaces" / subcommand
    data_with_spaces = tmp_path / "data dir with spaces" / subcommand
    cfg_path = REPO_ROOT / config_rel

    captured: dict[str, Any] = {}

    def _fake_runner(cfg: Any, only_experiment: str | None = None) -> Path:
        captured["cfg"] = cfg
        captured["only_experiment"] = only_experiment
        return Path(cfg.output_dir)

    with patch("vision_bench.benchmarks.runner.run_benchmark_suite", side_effect=_fake_runner):
        rc = cli_main(
            [
                subcommand,
                "--config",
                str(cfg_path),
                "--device",
                "cpu",
                "--output-dir",
                str(out_with_spaces),
                "--data-dir",
                str(data_with_spaces),
            ]
        )

    assert rc == 0
    assert captured["only_experiment"] == expected_only
    cfg = captured["cfg"]
    assert cfg.device == "cpu"
    assert cfg.output_dir == str(out_with_spaces)
    assert cfg.data_dir == str(data_with_spaces)


@pytest.mark.parametrize("data_arg", ["custom_rel_data/sub", None])
def test_run_subcommand_preserves_only_flag_and_data_dir_semantics(data_arg: str | None) -> None:
    captured: dict[str, Any] = {}

    def _fake_runner(cfg: Any, only_experiment: str | None = None) -> Path:
        captured["cfg"] = cfg
        captured["only_experiment"] = only_experiment
        return Path(cfg.output_dir)

    argv = ["run", "--config", str(REPO_ROOT / "configs/full_gpu.yaml"), "--only", "exp_f"]
    if data_arg is not None:
        argv.extend(["--data-dir", data_arg])

    with patch("vision_bench.benchmarks.runner.run_benchmark_suite", side_effect=_fake_runner):
        rc = cli_main(argv)

    assert rc == 0
    assert captured["only_experiment"] == "exp_f"
    expected_data = data_arg if data_arg is not None else "data"
    assert captured["cfg"].data_dir == expected_data


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["regions", "--config", "configs/regions.yaml", "--only", "exp_c"],
        ["run", "--config", "configs/full_gpu.yaml", "--only", "not_a_real_exp"],
        ["adaptive"],
        ["unknown-cmd"],
    ],
)
def test_invalid_cli_arguments_return_nonzero_exit_code(bad_argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_main(bad_argv)
    assert exc_info.value.code != 0


def test_custom_data_dir_with_spaces_persisted_in_resolved_config(tmp_path: Path) -> None:
    """End-to-end CLI -> runner -> config_resolved.json persistence check with spaces in paths."""
    out_dir = tmp_path / "results dir"
    data_dir = tmp_path / "custom data dir"
    cfg_path = tmp_path / "mini.yaml"
    cfg_path.write_text(
        f"""
name: data_dir_test
seed: 42
device: cpu
pretrained: false
allow_tf32: false
output_dir: default_results
data_dir: default_data
cache_dir: {(tmp_path / "cache").as_posix()}

batch_scaling:
  enabled: true
  models: [mobilenet_v3_large]
  batch_sizes: [1]
  precisions: [fp32]
  warmup_iters: 1
  timed_iters: 1
  num_trials: 1
  include_e2e_transfer: false

precision_reliability:
  enabled: false
region_batching:
  enabled: false
backend_comparison:
  enabled: false
profiling:
  enabled: false
""",
        encoding="utf-8",
    )
    rc = cli_main(
        [
            "run",
            "--config",
            str(cfg_path),
            "--only",
            "exp_a",
            "--output-dir",
            str(out_dir),
            "--data-dir",
            str(data_dir),
        ]
    )
    assert rc == 0

    manifest = json.loads((out_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    run_id = manifest["experiments"]["exp_a_batch_scaling"]["run_id"]
    resolved = json.loads((out_dir / "runs" / run_id / "config_resolved.json").read_text(encoding="utf-8"))
    assert Path(resolved["suite"]["data_dir"]) == data_dir
    assert Path(resolved["suite"]["output_dir"]) == out_dir
