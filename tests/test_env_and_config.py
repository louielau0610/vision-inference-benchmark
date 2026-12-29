"""Tests for environment diagnostics and YAML configuration loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vision_bench.config import load_config
from vision_bench.env_info import collect_environment_info, format_doctor_report


def test_environment_report_and_serialization(tmp_path: Path) -> None:
    report = collect_environment_info(work_dir=tmp_path)
    assert report.python_version
    assert report.pytorch_version
    assert report.ram_total_gb > 0
    assert report.disk_free_gb >= 0

    out_file = tmp_path / "env.json"
    report.save(out_file)
    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["pytorch_version"] == report.pytorch_version

    formatted = format_doctor_report(report)
    assert "Environment Doctor" in formatted
    assert "PyTorch" in formatted


@pytest.mark.parametrize(
    "cfg_name",
    [
        "quickstart.yaml",
        "full_gpu.yaml",
        "regions.yaml",
        "profiling.yaml",
        "adaptive.yaml",
        "region_workload.yaml",
    ],
)
def test_bundled_configs_parse_cleanly(cfg_name: str) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "configs" / cfg_name)
    assert cfg.seed == 42
    assert cfg.output_dir


def test_invalid_config_keys_raise(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: bad\nunknown_option: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown top-level configuration keys"):
        load_config(bad)
