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
    sha256_file,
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

    # Explicit --allow-unverified generates a clearly stamped diagnostic report in report_unverified.md
    # without creating/overwriting verified formal report.md!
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
    assert not (out_dir / "report.md").exists()
    assert (out_dir / "report_unverified.md").exists()
    diag_text = (out_dir / "report_unverified.md").read_text(encoding="utf-8")
    assert "UNVERIFIED DIAGNOSTIC REPORT" in diag_text
    assert "Integrity Valid**: False" in diag_text


def test_formal_report_excludes_unregistered_and_orphan_experiment_artifacts(tmp_path: Path) -> None:
    """Covers P0-2A & B: unregistered/tampered JSONs and orphan runs/ files NEVER leak into formal reports."""
    import shutil

    repo_root = Path(__file__).resolve().parents[1]
    suite = tmp_path / "partial_full_gpu"
    shutil.copytree(repo_root / "results" / "full_gpu", suite)

    # 1. Remove exp_f from suite_manifest.json while leaving & tampering exp_f_adaptive_precision.json on disk
    m = json.loads((suite / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    del m["experiments"]["exp_f_adaptive_precision"]
    # Also remove exp_c from manifest and delete top-level exp_c, leaving an orphan under runs/old_orphan/
    del m["experiments"]["exp_c_region_batching"]
    (suite / "exp_c_region_batching.json").unlink()
    orphan_dir = suite / "runs" / "old_orphan_exp_c"
    orphan_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo_root / "results" / "full_gpu" / "exp_c_region_batching.json", orphan_dir / "exp_c_region_batching.json")
    write_text_canonical(suite / SUITE_MANIFEST_FILENAME, json.dumps(m, indent=2) + "\n")

    f_json = suite / "exp_f_adaptive_precision.json"
    f_obj = json.loads(f_json.read_text(encoding="utf-8"))
    f_obj["data_reuse_disclosure"] = "TAMPERED_UNREGISTERED_SENTINEL_12345"
    write_text_canonical(f_json, json.dumps(f_obj, indent=2) + "\n")

    # 2. Generate formal report on this valid partial suite (5 registered experiments: A, B, D, E, F2)
    figs_dir = tmp_path / "formal_figs"
    report_path, generated = generate_all_reports_and_figures(suite, figures_dir=figs_dir)
    assert report_path.name == "report.md"
    rep_txt = report_path.read_text(encoding="utf-8")

    # Must warn about unregistered exp_f_adaptive_precision.json and STRICTLY exclude both Exp F and orphan Exp C!
    assert "Unregistered experiment artifact" in rep_txt
    assert "exp_f_adaptive_precision.json" in rep_txt
    assert "TAMPERED_UNREGISTERED_SENTINEL_12345" not in rep_txt
    assert "## Experiment F —" not in rep_txt
    assert "## Experiment C —" not in rep_txt
    # Valid registered experiments (e.g. A, E, F2) MUST be present!
    assert "## Experiment E —" in rep_txt
    assert "## Experiment F2 —" in rep_txt

    fig_names = {p.name for p in generated}
    assert "fig9_profiling_ab.png" in fig_names
    assert "fig15_region_workload_scaling.png" in fig_names
    # No Experiment F or orphan Experiment C figures generated!
    assert "fig6_region_batching.png" not in fig_names
    assert not any(n.startswith(("fig10_", "fig11_", "fig12_", "fig13_", "fig14_")) for n in fig_names)

    # 3. Diagnostic mode on a corrupted directory MUST NOT overwrite the verified formal report.md!
    verified_report_bytes = report_path.read_bytes()
    (suite / "exp_e_profiling.json").write_bytes((suite / "exp_e_profiling.json").read_bytes() + b" ")
    diag_path, _ = generate_all_reports_and_figures(suite, allow_unverified=True)
    assert diag_path.name == "report_unverified.md"
    assert (suite / "figures_unverified").exists()
    assert report_path.read_bytes() == verified_report_bytes
    assert "UNVERIFIED DIAGNOSTIC REPORT" in diag_path.read_text(encoding="utf-8")


def test_formal_report_rejects_missing_or_empty_manifest(tmp_path: Path) -> None:
    # Missing manifest -> formal report fails fast!
    d_miss = tmp_path / "no_manifest"
    d_miss.mkdir()
    write_text_canonical(d_miss / "exp_a_batch_scaling.json", '{"experiment": "exp_a_batch_scaling", "records": []}\n')
    with pytest.raises(ProvenanceIntegrityError):
        generate_all_reports_and_figures(d_miss)
    assert not (d_miss / "report.md").exists()

    # Empty experiments -> formal report fails fast!
    d_empty = tmp_path / "empty_manifest"
    d_empty.mkdir()
    write_text_canonical(
        d_empty / SUITE_MANIFEST_FILENAME,
        '{"schema_version": "2.0", "updated_utc": "2026-01-01T00:00:00+00:00", "experiments": {}}\n',
    )
    with pytest.raises(ProvenanceIntegrityError):
        generate_all_reports_and_figures(d_empty)
    assert not (d_empty / "report.md").exists()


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


def test_diagnostic_report_with_explicit_figures_dir_preserves_formal_figures_and_report(
    tmp_path: Path,
) -> None:
    """Unverified diagnostic mode with explicit --figures-dir must NEVER overwrite formal report.md, PNGs, or SVGs."""
    out_dir = tmp_path / "suite_results"
    formal_figs = tmp_path / "formal_figures"
    cfg_path = tmp_path / "cfg_two_bs.yaml"
    cfg_path.write_text(
        f"""
name: diag_isolation_test
seed: 42
device: cpu
pretrained: false
allow_tf32: false
output_dir: {out_dir.as_posix()}
data_dir: {(tmp_path / "data").as_posix()}
cache_dir: {(tmp_path / "cache").as_posix()}

batch_scaling:
  enabled: true
  models: [mobilenet_v3_large]
  batch_sizes: [1, 2]
  precisions: [fp32]
  warmup_iters: 1
  timed_iters: 1
  num_trials: 2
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
    run_benchmark_suite(load_config(cfg_path), only_experiment="exp_a")

    # 1. Generate formal verified report + PNG/SVG figures into explicit formal_figs
    formal_report, formal_generated = generate_all_reports_and_figures(out_dir, figures_dir=formal_figs)
    assert formal_report == out_dir / "report.md"
    assert formal_generated
    formal_fig_files = sorted(
        p for p in formal_figs.iterdir() if p.is_file() and p.suffix in {".png", ".svg"}
    )
    assert any(p.suffix == ".png" for p in formal_fig_files)
    assert any(p.suffix == ".svg" for p in formal_fig_files)

    formal_report_sha = sha256_file(formal_report)
    formal_fig_hashes = {p.name: sha256_file(p) for p in formal_fig_files}

    # 2. Tamper with raw artifact so integrity validation fails
    exp_a_json = out_dir / "exp_a_batch_scaling.json"
    tampered = json.loads(exp_a_json.read_text(encoding="utf-8"))
    tampered["records"][0]["throughput_mean_ips"] = 999999.0
    write_text_canonical(exp_a_json, json.dumps(tampered, indent=2) + "\n")

    # 3. Invoke CLI diagnostic mode WITH explicit --figures-dir pointing to formal_figs
    rc = cli_main(
        [
            "report",
            "--input",
            str(out_dir),
            "--figures-dir",
            str(formal_figs),
            "--allow-unverified",
        ]
    )
    assert rc == 0

    # 4. Formal report.md AND every pre-existing PNG & SVG in formal_figs MUST have identical SHA-256!
    assert sha256_file(formal_report) == formal_report_sha
    for name, expected_sha in formal_fig_hashes.items():
        assert sha256_file(formal_figs / name) == expected_sha, f"Formal figure {name} was overwritten!"

    # 5. Diagnostic report & figures MUST be isolated cleanly
    diag_report = out_dir / "report_unverified.md"
    diag_figs_dir = formal_figs / "figures_unverified"
    assert diag_report.exists()
    assert diag_figs_dir.exists()
    diag_txt = diag_report.read_text(encoding="utf-8")
    assert "UNVERIFIED DIAGNOSTIC REPORT" in diag_txt
    assert "figures_unverified" in diag_txt

    diag_fig_files = sorted(
        p for p in diag_figs_dir.iterdir() if p.is_file() and p.suffix in {".png", ".svg"}
    )
    assert any(p.suffix == ".png" for p in diag_fig_files)
    assert any(p.suffix == ".svg" for p in diag_fig_files)

    # Also verify Python API return paths are strictly inside isolated diagnostic directory
    ret_report, ret_figs = generate_all_reports_and_figures(
        out_dir, figures_dir=formal_figs, allow_unverified=True
    )
    assert ret_report == diag_report
    assert ret_figs
    assert all(p.parent == diag_figs_dir for p in ret_figs)
    for name, expected_sha in formal_fig_hashes.items():
        assert sha256_file(formal_figs / name) == expected_sha
