"""Tests for experiment provenance, incremental manifests, legacy migration, and audit checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vision_bench.benchmarks.runner import run_benchmark_suite
from vision_bench.cli import main as cli_main
from vision_bench.config import load_config
from vision_bench.env_info import collect_environment_info
from vision_bench.io_utils import detect_line_endings, write_text_canonical
from vision_bench.provenance import (
    SUITE_MANIFEST_FILENAME,
    ProvenanceIntegrityError,
    begin_experiment_run,
    finalize_experiment_run,
    load_suite_manifest,
    migrate_legacy_results,
    validate_suite_manifest,
)
from vision_bench.visualization.plots import generate_all_reports_and_figures


def _write_mini_config(path: Path, out_dir: Path, data_dir: Path, cache_dir: Path) -> None:
    path.write_text(
        f"""
name: prov_test
seed: 42
device: cpu
pretrained: false
allow_tf32: false
randomize_order: true
output_dir: {out_dir.as_posix()}
data_dir: {data_dir.as_posix()}
cache_dir: {cache_dir.as_posix()}

batch_scaling:
  enabled: true
  models: [mobilenet_v3_large]
  batch_sizes: [1, 2]
  precisions: [fp32]
  warmup_iters: 1
  timed_iters: 2
  num_trials: 2
  include_e2e_transfer: false

precision_reliability:
  enabled: false

region_batching:
  enabled: true
  models: [mobilenet_v3_large]
  strategies: [sequential, cross_image]
  regions_per_image: [1, 2]
  num_images: 2
  max_batch_size: 4
  precision: fp32
  warmup_trials: 1
  num_trials: 2
  dataset: synthetic_regions

backend_comparison:
  enabled: false

profiling:
  enabled: false
""",
        encoding="utf-8",
    )


def test_sequential_incremental_execution_and_config_isolation(tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    cfg_path = tmp_path / "cfg.yaml"
    _write_mini_config(cfg_path, out_dir, tmp_path / "data", tmp_path / "cache")
    cfg = load_config(cfg_path)

    # Step 1: Run ONLY Experiment A
    run_benchmark_suite(cfg, only_experiment="exp_a")
    m1 = load_suite_manifest(out_dir)
    assert "exp_a_batch_scaling" in m1["experiments"]
    assert "exp_c_region_batching" not in m1["experiments"]
    run_a_id = m1["experiments"]["exp_a_batch_scaling"]["run_id"]

    # Step 2: Incrementally run ONLY Experiment C — must NOT overwrite Experiment A metadata!
    run_benchmark_suite(cfg, only_experiment="exp_c")
    m2 = load_suite_manifest(out_dir)
    assert "exp_a_batch_scaling" in m2["experiments"]
    assert "exp_c_region_batching" in m2["experiments"]
    assert m2["experiments"]["exp_a_batch_scaling"]["run_id"] == run_a_id
    run_c_id = m2["experiments"]["exp_c_region_batching"]["run_id"]
    assert run_a_id != run_c_id

    # Verify config isolation between isolated run directories
    cfg_a = json.loads((out_dir / "runs" / run_a_id / "config_resolved.json").read_text())
    cfg_c = json.loads((out_dir / "runs" / run_c_id / "config_resolved.json").read_text())
    assert "batch_scaling" in cfg_a and "region_batching" not in cfg_a
    assert "region_batching" in cfg_c and "batch_scaling" not in cfg_c

    # Verify native git SHA was captured cleanly (non-null inside repo)
    prov_a = json.loads((out_dir / "runs" / run_a_id / "provenance.json").read_text())
    assert prov_a["status"] == "completed"
    assert prov_a["provenance_origin"] == "native"
    assert prov_a["seed"] == 42

    # Audit passes cleanly
    audit = validate_suite_manifest(out_dir)
    assert audit.is_valid is True
    assert set(audit.experiments_audited) == {"exp_a_batch_scaling", "exp_c_region_batching"}

    # Report embeds provenance table & every produced text artifact uses canonical LF bytes
    report_path, _ = generate_all_reports_and_figures(out_dir, figures_dir=tmp_path / "figs")
    report_text = report_path.read_text(encoding="utf-8")
    assert "Provenance & Reproducibility Audit" in report_text
    assert run_a_id in report_text
    assert run_c_id in report_text

    for produced in out_dir.rglob("*"):
        if produced.is_file() and produced.suffix in {".json", ".csv", ".md"}:
            raw = produced.read_bytes()
            assert b"\r" not in raw, f"CRLF detected in newly produced artifact {produced}"
            assert detect_line_endings(raw) in {"LF", "NONE"}


def test_interrupted_failed_missing_and_stale_artifact_detection(tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    env = collect_environment_info(work_dir=tmp_path)

    # Create one completed run
    prov1, run_dir1 = begin_experiment_run(
        output_dir=out_dir,
        suite_name="test",
        experiment_name="exp_a_batch_scaling",
        device="cpu",
        seed=42,
        env=env,
        resolved_config={"batch_scaling": {"batch_sizes": [1]}},
        measurement_protocol={"num_trials": 2},
        models=["mobilenet_v3_large"],
        dataset="synthetic_gaussian",
        precision_modes=["fp32"],
    )
    art_run = run_dir1 / "exp_a_batch_scaling.json"
    art_top = out_dir / "exp_a_batch_scaling.json"
    payload = {"experiment": "exp_a_batch_scaling", "records": []}
    art_run.write_text(json.dumps(payload), encoding="utf-8")
    art_top.write_text(json.dumps(payload), encoding="utf-8")
    finalize_experiment_run(out_dir, run_dir1, prov1, payload, [("raw_json", art_top, art_run)])

    # Simulate an interrupted run (stays in "running" state)
    prov_int, _ = begin_experiment_run(
        output_dir=out_dir,
        suite_name="test",
        experiment_name="exp_b_precision_reliability",
        device="cuda",  # Different device to also test cross-device check if promoted
        seed=42,
        env=env,
        resolved_config={},
        measurement_protocol={},
        models=["resnet50"],
        dataset="imagenette",
        precision_modes=["fp32"],
    )

    # Simulate a failed rerun of exp_a — must NOT clobber the valid completed exp_a slot!
    prov_fail, run_dir_fail = begin_experiment_run(
        output_dir=out_dir,
        suite_name="test",
        experiment_name="exp_a_batch_scaling",
        device="cpu",
        seed=42,
        env=env,
        resolved_config={},
        measurement_protocol={},
        models=["mobilenet_v3_large"],
        dataset="synthetic_gaussian",
        precision_modes=["fp32"],
    )
    finalize_experiment_run(
        out_dir, run_dir_fail, prov_fail, None, [], error=RuntimeError("simulated crash")
    )

    manifest = load_suite_manifest(out_dir)
    assert manifest["experiments"]["exp_a_batch_scaling"]["run_id"] == prov1.run_id

    audit = validate_suite_manifest(out_dir)
    assert audit.is_valid is True
    assert any("Interrupted run" in w and prov_int.run_id in w for w in audit.warnings)
    assert any("Failed run" in w and prov_fail.run_id in w for w in audit.warnings)

    # Stale / tampered artifact checksum detection
    art_top.write_text(json.dumps({"experiment": "exp_a_batch_scaling", "tampered": True}), encoding="utf-8")
    audit_stale = validate_suite_manifest(out_dir)
    assert audit_stale.is_valid is False
    assert any("checksum mismatch" in e for e in audit_stale.errors)

    # Missing artifact detection
    art_top.unlink()
    audit_missing = validate_suite_manifest(out_dir)
    assert audit_missing.is_valid is False
    assert any("Missing artifact" in e for e in audit_missing.errors)


def test_legacy_migration_marks_unverified_fields_honestly(tmp_path: Path) -> None:
    out_dir = tmp_path / "legacy_run"
    out_dir.mkdir()

    # Construct minimal pre-v2 legacy directory (no suite_manifest.json, overwritten manifest.json)
    (out_dir / "environment.json").write_text(
        json.dumps(
            {
                "timestamp_utc": "2026-12-29T13:55:59+00:00",
                "os_platform": "Windows-11",
                "cpu_model": "TestCPU",
                "pytorch_version": "2.14.1+cu126",
                "git_commit": None,
                "git_dirty": None,
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "manifest.json").write_text(
        json.dumps({"experiments_run": ["exp_d_backend_comparison"]}), encoding="utf-8"
    )
    (out_dir / "exp_a_batch_scaling.json").write_text(
        json.dumps(
            {
                "experiment": "exp_a_batch_scaling",
                "dataset_provenance": {"name": "synthetic_gaussian", "seed": 42},
                "tf32_state": {"tf32_matmul_allowed": False},
                "records": [{"model": "resnet50", "precision": "fp32", "device": "cuda"}],
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "exp_d_backend_comparison.json").write_text(
        json.dumps(
            {
                "experiment": "exp_d_backend_comparison",
                "dataset_provenance": {"name": "synthetic_gaussian", "seed": 42},
                "records": [{"model": "resnet50", "precision": "fp32", "device": "cuda"}],
            }
        ),
        encoding="utf-8",
    )

    manifest = migrate_legacy_results(out_dir)
    assert (out_dir / SUITE_MANIFEST_FILENAME).exists()
    assert set(manifest["experiments"].keys()) == {"exp_a_batch_scaling", "exp_d_backend_comparison"}

    # Unverified git commit MUST be labeled 'legacy_unknown', NEVER fabricated!
    assert manifest["experiments"]["exp_a_batch_scaling"]["git_commit"] == "legacy_unknown"
    # Exp A was NOT in the last legacy manifest, so its timestamp cannot be inferred from environment.json
    assert manifest["experiments"]["exp_a_batch_scaling"]["timestamp_utc"] == "legacy_unknown"
    # Exp D WAS in the last legacy manifest, so its timestamp IS backed by environment.json
    assert manifest["experiments"]["exp_d_backend_comparison"]["timestamp_utc"] == "2026-12-29T13:55:59+00:00"

    audit = validate_suite_manifest(out_dir)
    assert audit.is_valid is True
    assert any("migrated legacy provenance" in w for w in audit.warnings)


def test_incompatible_devices_trigger_warning(tmp_path: Path) -> None:
    out_dir = tmp_path / "mixed"
    env = collect_environment_info(work_dir=tmp_path)

    for exp_name, dev in [("exp_a_batch_scaling", "cpu"), ("exp_c_region_batching", "cuda")]:
        prov, rdir = begin_experiment_run(
            output_dir=out_dir,
            suite_name="mixed",
            experiment_name=exp_name,
            device=dev,
            seed=42,
            env=env,
            resolved_config={},
            measurement_protocol={},
            models=["resnet50"],
            dataset="synthetic",
            precision_modes=["fp32"],
        )
        p_top = out_dir / f"{exp_name}.json"
        p_run = rdir / f"{exp_name}.json"
        p_top.write_text("{}", encoding="utf-8")
        p_run.write_text("{}", encoding="utf-8")
        finalize_experiment_run(out_dir, rdir, prov, {}, [("raw_json", p_top, p_run)])

    audit = validate_suite_manifest(out_dir)
    assert audit.is_valid is True
    assert any("Incompatible devices" in w for w in audit.warnings)


@pytest.mark.parametrize("has_manifest", [False])
def test_audit_without_manifest_warns_cleanly(tmp_path: Path, has_manifest: bool) -> None:
    audit = validate_suite_manifest(tmp_path)
    assert audit.has_suite_manifest is has_manifest
    assert audit.is_valid is False
    assert audit.warnings


def test_report_refuses_corrupted_artifacts_by_default_and_allows_explicit_diagnostic_override(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "results"
    cfg_path = tmp_path / "cfg.yaml"
    _write_mini_config(cfg_path, out_dir, tmp_path / "data", tmp_path / "cache")
    cfg = load_config(cfg_path)
    run_benchmark_suite(cfg, only_experiment="exp_a")

    # Tamper with raw JSON output
    exp_a_json = out_dir / "exp_a_batch_scaling.json"
    write_text_canonical(exp_a_json, exp_a_json.read_text(encoding="utf-8") + "\n")

    # Default formal report MUST fail fast and NOT write report.md
    with pytest.raises(ProvenanceIntegrityError) as exc_info:
        generate_all_reports_and_figures(out_dir, figures_dir=tmp_path / "figs_blocked")
    err_msg = str(exc_info.value)
    assert "exp_a_batch_scaling" in err_msg
    assert "exp_a_batch_scaling.json" in err_msg
    assert "expected" in err_msg and "actual" in err_msg and "recovery" in err_msg
    assert not (out_dir / "report.md").exists()

    # CLI report command MUST return non-zero exit code 2
    code = cli_main(["report", "--input", str(out_dir), "--figures-dir", str(tmp_path / "figs_cli")])
    assert code == 2
    captured = capsys.readouterr()
    assert "Artifact integrity validation failed" in captured.err
    assert not (out_dir / "report.md").exists()

    # Explicit --allow-unverified generates a clearly stamped diagnostic report
    code_diag = cli_main(
        [
            "report",
            "--input",
            str(out_dir),
            "--figures-dir",
            str(tmp_path / "figs_diag"),
            "--allow-unverified",
        ]
    )
    assert code_diag == 0
    diag_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "UNVERIFIED DIAGNOSTIC REPORT" in diag_text
    assert "Integrity Valid**: False" in diag_text


def test_historical_legacy_warnings_do_not_block_formal_report(tmp_path: Path) -> None:
    out_dir = tmp_path / "legacy_ok"
    out_dir.mkdir()
    write_text_canonical(
        out_dir / "exp_a_batch_scaling.json",
        json.dumps(
            {
                "experiment": "exp_a_batch_scaling",
                "dataset_provenance": {"name": "synthetic_gaussian", "seed": 42},
                "records": [],
            },
            indent=2,
        )
        + "\n",
    )
    migrate_legacy_results(out_dir)
    audit = validate_suite_manifest(out_dir)
    assert audit.is_valid is True
    assert any("migrated legacy provenance" in w for w in audit.warnings)

    report_path, _ = generate_all_reports_and_figures(out_dir, figures_dir=tmp_path / "figs_leg")
    assert report_path.exists()
    txt = report_path.read_text(encoding="utf-8")
    assert "UNVERIFIED DIAGNOSTIC REPORT" not in txt
    assert "migrated legacy provenance" in txt
