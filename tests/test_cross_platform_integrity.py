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
    assert res_block["status"] == "aborted_preflight_failed"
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


def test_validator_fault_injection_structural_and_semantic_guards(tmp_path: Path) -> None:
    """Covers all P0-2C validator hardening checks without raw Python tracebacks."""
    base = _make_synthetic_suite(tmp_path, write_crlf=False)
    assert validate_suite_manifest(base).is_valid is True

    # 1. Missing manifest -> structured missing_manifest error, CLI returns 2
    empty_dir = tmp_path / "no_manifest"
    empty_dir.mkdir()
    aud_no = validate_suite_manifest(empty_dir)
    assert aud_no.is_valid is False
    assert any(i.issue_type == "missing_manifest" for i in aud_no.integrity_issues)
    assert cli_main(["provenance", "--input", str(empty_dir)]) == 2

    # 2. Empty experiments -> empty_experiments
    s_empty = tmp_path / "empty_exps"
    s_empty.mkdir()
    write_json_canonical(
        s_empty / SUITE_MANIFEST_FILENAME,
        {"schema_version": "2.0", "updated_utc": "2026-01-01T00:00:00+00:00", "experiments": {}},
    )
    aud_empty = validate_suite_manifest(s_empty)
    assert aud_empty.is_valid is False
    assert any(i.issue_type == "empty_experiments" for i in aud_empty.integrity_issues)

    # 3. Corrupted JSON in suite_manifest.json -> structured corrupted_manifest (no JSONDecodeError!)
    s_badjson = tmp_path / "corrupt_manifest"
    s_badjson.mkdir()
    (s_badjson / SUITE_MANIFEST_FILENAME).write_text("{not valid json", encoding="utf-8")
    aud_badjson = validate_suite_manifest(s_badjson)
    assert aud_badjson.is_valid is False
    assert any(i.issue_type == "corrupted_manifest" for i in aud_badjson.integrity_issues)
    assert cli_main(["provenance", "--input", str(s_badjson)]) == 2

    # 4. Unsupported schema_version -> invalid_schema
    s_schema = tmp_path / "bad_schema"
    shutil.copytree(base, s_schema)
    ms = json.loads((s_schema / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    ms["schema_version"] = "99.0"
    write_json_canonical(s_schema / SUITE_MANIFEST_FILENAME, ms)
    assert any(i.issue_type == "invalid_schema" for i in validate_suite_manifest(s_schema).integrity_issues)

    # 5. Manifest status='failed' while provenance status='completed' -> MUST FAIL
    s_stat = tmp_path / "manifest_failed"
    shutil.copytree(base, s_stat)
    m_st = json.loads((s_stat / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    m_st["experiments"]["exp_alpha"]["status"] = "failed"
    write_json_canonical(s_stat / SUITE_MANIFEST_FILENAME, m_st)
    aud_st = validate_suite_manifest(s_stat)
    assert aud_st.is_valid is False
    assert any(i.issue_type == "invalid_run_ref" for i in aud_st.integrity_issues)

    # 6. Native run_relative_path=None + deleted run copy -> MUST FAIL
    s_null = tmp_path / "null_run_rel"
    shutil.copytree(base, s_null)
    m_n = json.loads((s_null / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    pv_n_p = s_null / m_n["experiments"]["exp_alpha"]["provenance_path"]
    pv_n = json.loads(pv_n_p.read_text(encoding="utf-8"))
    for lst in (m_n["experiments"]["exp_alpha"]["artifacts"], pv_n["artifacts"]):
        for a in lst:
            if a["relative_path"] == "exp_alpha.json":
                a["run_relative_path"] = None
    write_json_canonical(s_null / SUITE_MANIFEST_FILENAME, m_n)
    write_json_canonical(pv_n_p, pv_n)
    (s_null / "runs" / "20260101T000001Z_alpha_111111" / "exp_alpha.json").unlink()
    aud_n = validate_suite_manifest(s_null)
    assert aud_n.is_valid is False
    assert any(i.issue_type == "inconsistent_mapping" for i in aud_n.integrity_issues)

    # 7. Deleted sha256 in BOTH manifest & prov + same-length numeric tamper -> MUST FAIL
    s_nosha = tmp_path / "no_sha"
    shutil.copytree(base, s_nosha)
    m_ns = json.loads((s_nosha / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    pv_ns_p = s_nosha / m_ns["experiments"]["exp_alpha"]["provenance_path"]
    pv_ns = json.loads(pv_ns_p.read_text(encoding="utf-8"))
    for lst in (m_ns["experiments"]["exp_alpha"]["artifacts"], pv_ns["artifacts"]):
        for a in lst:
            if a["relative_path"] == "exp_alpha.json":
                del a["sha256"]
    write_json_canonical(s_nosha / SUITE_MANIFEST_FILENAME, m_ns)
    write_json_canonical(pv_ns_p, pv_ns)
    ep = s_nosha / "exp_alpha.json"
    ep.write_bytes(ep.read_bytes().replace(b"12.345", b"12.346", 1))
    aud_ns = validate_suite_manifest(s_nosha)
    assert aud_ns.is_valid is False
    assert any(i.issue_type == "invalid_artifact_metadata" for i in aud_ns.integrity_issues)

    # 8. Missing size_bytes -> MUST FAIL
    s_nosz = tmp_path / "no_size"
    shutil.copytree(base, s_nosz)
    m_sz = json.loads((s_nosz / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    pv_sz_p = s_nosz / m_sz["experiments"]["exp_alpha"]["provenance_path"]
    pv_sz = json.loads(pv_sz_p.read_text(encoding="utf-8"))
    for lst in (m_sz["experiments"]["exp_alpha"]["artifacts"], pv_sz["artifacts"]):
        for a in lst:
            if a["relative_path"] == "exp_alpha.json":
                del a["size_bytes"]
    write_json_canonical(s_nosz / SUITE_MANIFEST_FILENAME, m_sz)
    write_json_canonical(pv_sz_p, pv_sz)
    assert any(i.issue_type == "invalid_artifact_metadata" for i in validate_suite_manifest(s_nosz).integrity_issues)

    # 9. Invalid SHA-256 format -> MUST FAIL
    s_badsha = tmp_path / "bad_sha_fmt"
    shutil.copytree(base, s_badsha)
    m_bs = json.loads((s_badsha / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    pv_bs_p = s_badsha / m_bs["experiments"]["exp_alpha"]["provenance_path"]
    pv_bs = json.loads(pv_bs_p.read_text(encoding="utf-8"))
    for lst in (m_bs["experiments"]["exp_alpha"]["artifacts"], pv_bs["artifacts"]):
        for a in lst:
            if a["relative_path"] == "exp_alpha.json":
                a["sha256"] = "not-a-valid-hex-sha"
    write_json_canonical(s_badsha / SUITE_MANIFEST_FILENAME, m_bs)
    write_json_canonical(pv_bs_p, pv_bs)
    assert any(i.issue_type == "invalid_artifact_metadata" for i in validate_suite_manifest(s_badsha).integrity_issues)

    # 10. Modified artifact role in manifest only -> inconsistent_mapping
    s_role = tmp_path / "bad_role"
    shutil.copytree(base, s_role)
    m_rl = json.loads((s_role / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    for a in m_rl["experiments"]["exp_alpha"]["artifacts"]:
        if a["relative_path"] == "exp_alpha.csv":
            a["role"] = "tampered_role"
    write_json_canonical(s_role / SUITE_MANIFEST_FILENAME, m_rl)
    assert any(i.issue_type == "inconsistent_mapping" for i in validate_suite_manifest(s_role).integrity_issues)

    # 11. Duplicate artifact entry -> duplicate_artifact
    s_dup = tmp_path / "dup_art"
    shutil.copytree(base, s_dup)
    m_dp = json.loads((s_dup / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    pv_dp_p = s_dup / m_dp["experiments"]["exp_alpha"]["provenance_path"]
    pv_dp = json.loads(pv_dp_p.read_text(encoding="utf-8"))
    m_dp["experiments"]["exp_alpha"]["artifacts"].append(dict(m_dp["experiments"]["exp_alpha"]["artifacts"][2]))
    pv_dp["artifacts"].append(dict(pv_dp["artifacts"][2]))
    write_json_canonical(s_dup / SUITE_MANIFEST_FILENAME, m_dp)
    write_json_canonical(pv_dp_p, pv_dp)
    assert any(i.issue_type == "duplicate_artifact" for i in validate_suite_manifest(s_dup).integrity_issues)

    # 12. primary_artifact pointing to CSV instead of raw_json -> inconsistent_mapping
    s_csvp = tmp_path / "primary_csv"
    shutil.copytree(base, s_csvp)
    m_cp = json.loads((s_csvp / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    m_cp["experiments"]["exp_alpha"]["primary_artifact"] = "exp_alpha.csv"
    write_json_canonical(s_csvp / SUITE_MANIFEST_FILENAME, m_cp)
    assert any(i.issue_type == "inconsistent_mapping" for i in validate_suite_manifest(s_csvp).integrity_issues)

    # 13. Corrupted per-run provenance JSON -> structured corrupted_provenance
    s_badpv = tmp_path / "corrupt_prov"
    shutil.copytree(base, s_badpv)
    (s_badpv / "runs" / "20260101T000001Z_alpha_111111" / "provenance.json").write_text(
        "{broken", encoding="utf-8"
    )
    assert any(i.issue_type == "corrupted_provenance" for i in validate_suite_manifest(s_badpv).integrity_issues)


def test_two_phase_migration_zero_partial_writes_on_preflight_failure_and_rollback_on_io_error(
    tmp_path: Path,
) -> None:
    """Covers P1-2: preflight failures leave entire directory byte-identical; commit errors roll back."""
    import vision_bench.provenance as prov_mod

    def _fresh_crlf(name: str) -> Path:
        return _make_synthetic_suite(tmp_path / name, write_crlf=True)

    # Case 1: Last experiment's (exp_beta) per-run copy corrupted -> exp_alpha MUST NOT be touched!
    s1 = _fresh_crlf("last_run_copy_corrupt")
    rc_beta = s1 / "runs" / "20260101T000002Z_beta_222222" / "exp_beta.json"
    rc_beta.write_bytes(rc_beta.read_bytes().replace(b"resnet50", b"corrupt0"))
    before1 = _snapshot_tree(s1)
    r1 = migrate_artifacts_to_canonical_lf(s1)
    assert r1["status"] == "aborted_preflight_failed"
    assert r1["files_modified"] == [] and r1["migrated_count"] == 0
    assert _snapshot_tree(s1) == before1

    # Case 2: Missing per-run copy -> zero files modified
    s2 = _fresh_crlf("missing_run_copy")
    (s2 / "runs" / "20260101T000002Z_beta_222222" / "exp_beta.csv").unlink()
    before2 = _snapshot_tree(s2)
    r2 = migrate_artifacts_to_canonical_lf(s2)
    assert r2["status"] == "aborted_preflight_failed"
    assert r2["files_modified"] == [] and r2["migrated_count"] == 0
    assert _snapshot_tree(s2) == before2

    # Case 3: Missing provenance.json -> zero files modified
    s3 = _fresh_crlf("missing_prov")
    (s3 / "runs" / "20260101T000002Z_beta_222222" / "provenance.json").unlink()
    before3 = _snapshot_tree(s3)
    r3 = migrate_artifacts_to_canonical_lf(s3)
    assert r3["status"] == "aborted_preflight_failed"
    assert r3["files_modified"] == [] and r3["migrated_count"] == 0
    assert _snapshot_tree(s3) == before3

    # Case 4: Inconsistent manifest vs provenance mapping -> zero files modified
    s4 = _fresh_crlf("inconsistent_map")
    m4 = json.loads((s4 / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    m4["experiments"]["exp_beta"]["artifacts"][0]["role"] = "wrong_role"
    write_json_canonical(s4 / SUITE_MANIFEST_FILENAME, m4)
    before4 = _snapshot_tree(s4)
    r4 = migrate_artifacts_to_canonical_lf(s4)
    assert r4["status"] == "aborted_preflight_failed"
    assert r4["files_modified"] == [] and r4["migrated_count"] == 0
    assert _snapshot_tree(s4) == before4

    # Case 5: Simulated OSError mid-Phase-2 commit -> rollback restores ALL earlier written files!
    s5 = _fresh_crlf("io_error_rollback")
    before5 = _snapshot_tree(s5)
    real_write = prov_mod.write_bytes_canonical
    call_counter = {"n": 0}

    def _flaky_write(path: Path, data: bytes, *, atomic: bool = False) -> Path:
        call_counter["n"] += 1
        if call_counter["n"] == 4:
            raise OSError("Simulated disk failure mid-commit")
        return real_write(path, data, atomic=atomic)

    orig_attr = prov_mod.write_bytes_canonical
    prov_mod.write_bytes_canonical = _flaky_write  # type: ignore[assignment]
    try:
        try:
            migrate_artifacts_to_canonical_lf(s5)
            raise AssertionError("Expected OSError during flaky commit")
        except OSError as exc:
            assert "Simulated disk failure" in str(exc)
    finally:
        prov_mod.write_bytes_canonical = orig_attr  # type: ignore[assignment]

    # Every file written before the 4th call must be restored cleanly to exact pre-migration bytes!
    assert _snapshot_tree(s5) == before5
