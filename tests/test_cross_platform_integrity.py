"""Stdlib-only cross-platform artifact integrity, canonical LF serialization, and migration tests.

Designed to run on both Linux and Windows CI without requiring PyTorch/NumPy/Pandas.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from vision_bench.cli import main as cli_main
from vision_bench.io_utils import (
    detect_line_endings,
    write_csv_canonical,
    write_json_canonical,
    write_text_canonical,
)
from vision_bench.provenance import (
    SUITE_MANIFEST_FILENAME,
    ArtifactRecord,
    RunProvenance,
    inventory_suite_artifacts,
    migrate_artifacts_to_canonical_lf,
    migrate_legacy_results,
    save_suite_manifest,
    sha256_file,
    validate_suite_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_suite(base: Path, *, write_crlf: bool = False) -> Path:
    """Create a self-contained two-experiment suite with top-level and per-run artifacts."""
    out = base / "suite"
    out.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "schema_version": "2.0",
        "updated_utc": "2026-01-01T00:00:00+00:00",
        "experiments": {},
        "run_history": [],
    }

    specs = [
        ("exp_alpha", "20260101T000001Z_alpha_111111", "exp_alpha.json", "exp_alpha.csv"),
        ("exp_beta", "20260101T000002Z_beta_222222", "exp_beta.json", "exp_beta.csv"),
    ]

    for exp_name, run_id, jname, cname in specs:
        run_dir = out / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "experiment": exp_name,
            "metric_sci": 6.5712537348923456e-09,
            "unicode_note": "Speedup 2.78× (±0.04, μs, ρ=0.014, 中文)",
            "nested": {"levels": [{"a": 1, "b": None}, {"x": 1e-12}]},
            "records": [
                {"model": "resnet50", "latency_ms": 12.345, "note": "ok — ✓", "missing_val": ""},
                {"model": "vit_b_16", "latency_ms": 1.25e-4, "note": "α/β", "missing_val": ""},
            ],
        }
        csv_rows = payload["records"]

        run_json = run_dir / jname
        top_json = out / jname
        run_csv = run_dir / cname
        top_csv = out / cname
        env_p = run_dir / "environment.json"
        cfg_p = run_dir / "config_resolved.json"

        write_json_canonical(run_json, payload)
        write_csv_canonical(run_csv, csv_rows)
        write_json_canonical(env_p, {"pytorch_version": "2.14.1+cu126", "os": "test"})
        write_json_canonical(cfg_p, {"name": exp_name, "seed": 42})

        if write_crlf:
            for p in (run_json, run_csv, env_p, cfg_p):
                p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))

        top_json.write_bytes(run_json.read_bytes())
        top_csv.write_bytes(run_csv.read_bytes())

        arts = [
            ArtifactRecord("environment", f"runs/{run_id}/environment.json", "environment.json", env_p.stat().st_size, sha256_file(env_p)),
            ArtifactRecord("config_resolved", f"runs/{run_id}/config_resolved.json", "config_resolved.json", cfg_p.stat().st_size, sha256_file(cfg_p)),
            ArtifactRecord("raw_json", jname, jname, top_json.stat().st_size, sha256_file(top_json)),
            ArtifactRecord("summary_csv", cname, cname, top_csv.stat().st_size, sha256_file(top_csv)),
        ]
        prov = RunProvenance(
            schema_version="2.0",
            run_id=run_id,
            experiment_name=exp_name,
            suite_name="unit_suite",
            status="completed",
            provenance_origin="native",
            timestamp_utc="2026-01-01T00:00:00+00:00",
            completed_utc="2026-01-01T00:00:05+00:00",
            git_commit="a" * 40,
            git_dirty=False,
            git_status_note="clean",
            seed=42,
            device="cpu",
            models=["resnet50"],
            dataset="synthetic",
            artifacts=arts,
        )
        prov_p = run_dir / "provenance.json"
        prov.save(prov_p)
        if write_crlf:
            prov_p.write_bytes(prov_p.read_bytes().replace(b"\n", b"\r\n"))

        manifest["experiments"][exp_name] = {
            "run_id": run_id,
            "status": "completed",
            "provenance_origin": "native",
            "timestamp_utc": prov.timestamp_utc,
            "completed_utc": prov.completed_utc,
            "git_commit": prov.git_commit,
            "git_dirty": prov.git_dirty,
            "device": "cpu",
            "seed": 42,
            "models": ["resnet50"],
            "dataset": "synthetic",
            "provenance_path": f"runs/{run_id}/provenance.json",
            "primary_artifact": jname,
            "artifacts": [a.__dict__ for a in arts],
        }
        manifest["run_history"].append(
            {
                "run_id": run_id,
                "experiment_name": exp_name,
                "status": "completed",
                "timestamp_utc": prov.timestamp_utc,
                "provenance_path": f"runs/{run_id}/provenance.json",
            }
        )

    save_suite_manifest(out, manifest)
    if write_crlf:
        for fn in (SUITE_MANIFEST_FILENAME, "manifest.json"):
            fp = out / fn
            fp.write_bytes(fp.read_bytes().replace(b"\n", b"\r\n"))
    return out


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    return {
        p.relative_to(root).as_posix(): (p.stat().st_size, sha256_file(p))
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_canonical_lf_json_csv_text_unicode_scientific_and_empty_files(tmp_path: Path) -> None:
    # Text with mixed CRLF and CR -> canonical LF
    txt_p = tmp_path / "sample.md"
    write_text_canonical(txt_p, "line1\r\nline2 — ±×≤\rline3 中文\n")
    raw_txt = txt_p.read_bytes()
    assert b"\r" not in raw_txt
    assert detect_line_endings(raw_txt) == "LF"
    assert raw_txt.decode("utf-8") == "line1\nline2 — ±×≤\nline3 中文\n"

    # Empty text file supported cleanly
    empty_p = tmp_path / "empty.txt"
    write_text_canonical(empty_p, "")
    assert empty_p.read_bytes() == b""
    assert detect_line_endings(empty_p.read_bytes()) == "NONE"

    # Nested JSON with scientific notation & UTF-8 round-trip
    nested_obj = {
        "small": 1.0475939950246295e-07,
        "tiny": 1e-15,
        "large": 1.23456789e18,
        "unicode": "ResNet-50 · 2.78× · μs · 中文",
        "nested": {"list": [{"k": [1, 2, None, True, False]}]},
    }
    json_p = tmp_path / "nested.json"
    write_json_canonical(json_p, nested_obj)
    raw_json = json_p.read_bytes()
    assert b"\r" not in raw_json
    assert detect_line_endings(raw_json) == "LF"
    assert json.loads(raw_json.decode("utf-8")) == nested_obj

    # CSV round-trip with scientific notation, non-ASCII, missing values
    rows = [
        {"name": "α", "val": "1.25e-07", "empty": None},
        {"name": "中文", "val": "0.999999", "empty": ""},
    ]
    csv_p = tmp_path / "table.csv"
    write_csv_canonical(csv_p, rows, fieldnames=["name", "val", "empty"])
    raw_csv = csv_p.read_bytes()
    assert b"\r" not in raw_csv
    assert detect_line_endings(raw_csv) == "LF"
    parsed = list(csv.DictReader(io.StringIO(raw_csv.decode("utf-8"))))
    assert parsed == [
        {"name": "α", "val": "1.25e-07", "empty": ""},
        {"name": "中文", "val": "0.999999", "empty": ""},
    ]

    # Empty CSV with headers only
    empty_csv = tmp_path / "empty.csv"
    write_csv_canonical(empty_csv, [], fieldnames=["a", "b"])
    assert empty_csv.read_bytes() == b"a,b\n"


def test_committed_full_gpu_artifacts_verify_cross_platform_and_read_only() -> None:
    """Directly validates the real checked-in results/full_gpu suite on Linux and Windows."""
    full_gpu = REPO_ROOT / "results" / "full_gpu"
    assert (full_gpu / SUITE_MANIFEST_FILENAME).exists()

    before = _snapshot_tree(full_gpu)
    audit = validate_suite_manifest(full_gpu)
    after = _snapshot_tree(full_gpu)

    # Validation MUST remain 100% read-only
    assert before == after
    assert audit.has_suite_manifest is True
    assert audit.is_valid is True, f"Integrity errors: {audit.errors}"
    assert len(audit.experiments_audited) == 7
    assert audit.artifacts_checked == 20
    assert audit.artifacts_verified == 20
    assert audit.errors == []

    # Verify CLI & stdlib module both exit 0 cleanly
    assert cli_main(["provenance", "--input", str(full_gpu)]) == 0
    proc = subprocess.run(
        [sys.executable, "-m", "vision_bench.provenance", "--input", str(full_gpu)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "verified=20/20" in proc.stdout


def test_mutating_real_numerical_value_triggers_integrity_failure(tmp_path: Path) -> None:
    """Copying committed results/full_gpu and modifying a single numeric digit MUST fail validation."""
    dst = tmp_path / "full_gpu_copy"
    shutil.copytree(REPO_ROOT / "results" / "full_gpu", dst)
    assert validate_suite_manifest(dst).is_valid is True

    exp_e_path = dst / "exp_e_profiling.json"
    txt = exp_e_path.read_text(encoding="utf-8")
    # Flip a single numerical digit without changing file size!
    mutated = txt.replace("710.1631099969381", "710.1631099969382", 1)
    assert len(mutated) == len(txt)
    write_text_canonical(exp_e_path, mutated)

    before_fail = _snapshot_tree(dst)
    audit = validate_suite_manifest(dst)
    after_fail = _snapshot_tree(dst)

    # Validator must detect corruption AND remain strictly read-only
    assert before_fail == after_fail
    assert audit.is_valid is False
    assert any(i.issue_type == "checksum_mismatch" and i.experiment == "exp_e_profiling" for i in audit.integrity_issues)
    assert cli_main(["provenance", "--input", str(dst)]) == 2


def test_integrity_catches_crlf_one_byte_size_checksum_missing_mapping_and_run_copy(tmp_path: Path) -> None:
    suite = _make_synthetic_suite(tmp_path, write_crlf=False)
    assert validate_suite_manifest(suite).is_valid is True

    # 1. Converting one LF file to CRLF MUST fail both size_mismatch and checksum_mismatch
    s_crlf = tmp_path / "case_crlf"
    shutil.copytree(suite, s_crlf)
    p = s_crlf / "exp_alpha.json"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    aud_crlf = validate_suite_manifest(s_crlf)
    assert aud_crlf.is_valid is False
    issue_types = {i.issue_type for i in aud_crlf.integrity_issues}
    assert {"size_mismatch", "checksum_mismatch"} <= issue_types

    # 2. One-byte same-length corruption MUST fail checksum_mismatch
    s_1b = tmp_path / "case_1byte"
    shutil.copytree(suite, s_1b)
    raw = bytearray((s_1b / "exp_alpha.csv").read_bytes())
    raw[-2] = ord("X") if raw[-2] != ord("X") else ord("Y")
    (s_1b / "exp_alpha.csv").write_bytes(bytes(raw))
    aud_1b = validate_suite_manifest(s_1b)
    assert aud_1b.is_valid is False
    assert any(i.issue_type == "checksum_mismatch" for i in aud_1b.integrity_issues)

    # 3. Incorrect recorded file size (tampered size_bytes in both manifest & prov) MUST fail size_mismatch
    s_size = tmp_path / "case_size"
    shutil.copytree(suite, s_size)
    m = json.loads((s_size / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    m["experiments"]["exp_alpha"]["artifacts"][2]["size_bytes"] += 1
    write_json_canonical(s_size / SUITE_MANIFEST_FILENAME, m)
    pv_p = s_size / m["experiments"]["exp_alpha"]["provenance_path"]
    pv = json.loads(pv_p.read_text(encoding="utf-8"))
    pv["artifacts"][2]["size_bytes"] += 1
    write_json_canonical(pv_p, pv)
    aud_size = validate_suite_manifest(s_size)
    assert aud_size.is_valid is False
    assert any(i.issue_type == "size_mismatch" for i in aud_size.integrity_issues)

    # 4. Per-run copy corruption while top-level stays valid MUST fail run_copy_mismatch
    s_rc = tmp_path / "case_run_copy"
    shutil.copytree(suite, s_rc)
    rc_path = s_rc / "runs" / "20260101T000001Z_alpha_111111" / "exp_alpha.json"
    rc_path.write_bytes(rc_path.read_bytes() + b" ")
    aud_rc = validate_suite_manifest(s_rc)
    assert aud_rc.is_valid is False
    assert any(i.issue_type == "run_copy_mismatch" for i in aud_rc.integrity_issues)

    # 5. Missing artifact MUST fail missing_artifact
    s_miss = tmp_path / "case_missing"
    shutil.copytree(suite, s_miss)
    (s_miss / "exp_beta.csv").unlink()
    aud_miss = validate_suite_manifest(s_miss)
    assert aud_miss.is_valid is False
    assert any(i.issue_type == "missing_artifact" for i in aud_miss.integrity_issues)

    # 6. Inconsistent artifact mapping between suite_manifest and provenance.json MUST fail
    s_map = tmp_path / "case_mapping"
    shutil.copytree(suite, s_map)
    m2 = json.loads((s_map / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    m2["experiments"]["exp_beta"]["artifacts"][0]["sha256"] = "0" * 64
    write_json_canonical(s_map / SUITE_MANIFEST_FILENAME, m2)
    aud_map = validate_suite_manifest(s_map)
    assert aud_map.is_valid is False
    assert any(i.issue_type == "inconsistent_mapping" for i in aud_map.integrity_issues)

    # 7. Invalid active run reference (status != completed) MUST fail
    s_ref = tmp_path / "case_ref"
    shutil.copytree(suite, s_ref)
    pv_b = s_ref / "runs" / "20260101T000002Z_beta_222222" / "provenance.json"
    pv_b_obj = json.loads(pv_b.read_text(encoding="utf-8"))
    pv_b_obj["status"] = "running"
    write_json_canonical(pv_b, pv_b_obj)
    aud_ref = validate_suite_manifest(s_ref)
    assert aud_ref.is_valid is False
    assert any(i.issue_type == "invalid_run_ref" for i in aud_ref.integrity_issues)


def test_lf_migration_preserves_data_is_idempotent_and_blocks_corrupted_files(tmp_path: Path) -> None:
    suite = _make_synthetic_suite(tmp_path, write_crlf=True)
    # Simulate Linux git checkout of CRLF-recorded artifacts (files on disk become LF while manifest still records CRLF SHA)
    for p in suite.rglob("*"):
        if p.is_file() and p.suffix in {".json", ".csv"}:
            p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))

    # Before migration: strict validation fails on EOL mismatch!
    pre_audit = validate_suite_manifest(suite)
    assert pre_audit.is_valid is False
    inv = inventory_suite_artifacts(suite)
    assert all(r["verification_status"] == "eol_mismatch_only" and r["migration_eligible"] for r in inv)

    pre_alpha = json.loads((suite / "exp_alpha.json").read_text(encoding="utf-8"))
    pre_csv = list(csv.reader(io.StringIO((suite / "exp_alpha.csv").read_text(encoding="utf-8"))))

    # Pass 1 migrates cleanly
    res1 = migrate_artifacts_to_canonical_lf(suite)
    assert res1["status"] == "migrated"
    assert res1["migrated_count"] == 8
    assert res1["blocked_artifacts"] == []

    # Data preserved verbatim & validation passes
    assert json.loads((suite / "exp_alpha.json").read_text(encoding="utf-8")) == pre_alpha
    assert list(csv.reader(io.StringIO((suite / "exp_alpha.csv").read_text(encoding="utf-8")))) == pre_csv
    assert validate_suite_manifest(suite).is_valid is True

    # Pass 2 is strictly idempotent (0 files modified!)
    snap_before_p2 = _snapshot_tree(suite)
    res2 = migrate_artifacts_to_canonical_lf(suite)
    snap_after_p2 = _snapshot_tree(suite)
    assert res2["status"] == "already_canonical_noop"
    assert res2["files_modified"] == []
    assert snap_before_p2 == snap_after_p2

    # Content corruption MUST block migration rather than silently re-hashing!
    corrupted = tmp_path / "corrupted_mig"
    shutil.copytree(_make_synthetic_suite(tmp_path / "src_corrupt", write_crlf=True), corrupted)
    bad_p = corrupted / "exp_alpha.json"
    bad_p.write_bytes(bad_p.read_bytes().replace(b"resnet50", b"corrupt0"))
    res_block = migrate_artifacts_to_canonical_lf(corrupted)
    assert res_block["status"] == "aborted_unexplained_mismatch"
    assert len(res_block["blocked_artifacts"]) == 1
    assert res_block["files_modified"] == []


def test_legacy_migration_and_interrupted_history_handling(tmp_path: Path) -> None:
    out = tmp_path / "legacy_only"
    out.mkdir()
    write_json_canonical(
        out / "exp_a_batch_scaling.json",
        {
            "experiment": "exp_a_batch_scaling",
            "dataset_provenance": {"name": "synthetic_gaussian", "seed": 42},
            "records": [{"model": "resnet50", "precision": "fp32", "device": "cpu"}],
        },
    )
    m1 = migrate_legacy_results(out)
    assert m1["experiments"]["exp_a_batch_scaling"]["git_commit"] == "legacy_unknown"
    assert validate_suite_manifest(out).is_valid is True

    # Legacy migration idempotence
    snap1 = _snapshot_tree(out)
    migrate_legacy_results(out)
    assert _snapshot_tree(out) == snap1

    # Interrupted run in run_history raises warning, NOT blocking error for valid active experiments
    m2 = json.loads((out / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    m2["run_history"].append(
        {
            "run_id": "20260101T010101Z_interrupted",
            "experiment_name": "exp_b_precision_reliability",
            "status": "running",
            "timestamp_utc": "2026-01-01T01:01:01+00:00",
        }
    )
    write_json_canonical(out / SUITE_MANIFEST_FILENAME, m2)
    aud = validate_suite_manifest(out)
    assert aud.is_valid is True
    assert any("Interrupted run" in w for w in aud.warnings)
