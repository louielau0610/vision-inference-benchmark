"""Stdlib-only experiment provenance tracking, strict integrity auditing, and safe LF migration."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vision_bench.io_utils import (
    detect_line_endings,
    normalize_crlf_bytes_to_lf,
    write_bytes_canonical,
    write_json_canonical,
)
from vision_bench.logging_utils import get_logger

if TYPE_CHECKING:
    from vision_bench.env_info import EnvironmentReport

logger = get_logger("provenance")

SUITE_MANIFEST_FILENAME = "suite_manifest.json"
LEGACY_MANIFEST_FILENAME = "manifest.json"
PROVENANCE_SCHEMA_VERSION = "2.0"


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def generate_run_id(experiment_key: str) -> str:
    """Generate a deterministic-format, collision-resistant run identifier."""
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = experiment_key.replace("exp_", "").replace("_", "")[:10]
    suffix = uuid.uuid4().hex[:6]
    return f"{stamp}_{short}_{suffix}"


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest over raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file's exact on-disk bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_strings(items: list[str]) -> str:
    """Compute a stable SHA-256 fingerprint over an ordered list of sample IDs."""
    h = hashlib.sha256()
    for item in items:
        h.update(item.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


@dataclass
class ArtifactRecord:
    """Tracked output file produced by an experiment run."""

    role: str  # e.g., "raw_json", "summary_csv", "environment", "config_resolved"
    relative_path: str
    run_relative_path: str | None
    size_bytes: int
    sha256: str


@dataclass
class IntegrityIssue:
    """Structured integrity failure for actionable error reporting."""

    experiment: str
    artifact_path: str
    issue_type: str  # missing_artifact, checksum_mismatch, size_mismatch, inconsistent_mapping, invalid_run_ref, run_copy_mismatch
    expected: str
    actual: str
    recovery_action: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProvenanceIntegrityError(RuntimeError):
    """Raised when formal report generation encounters failed artifact integrity checks."""

    def __init__(self, report: ProvenanceValidationReport) -> None:
        self.report = report
        lines = [
            "Artifact integrity validation failed; refusing to generate a formal report.",
            f"Detected {len(report.errors)} integrity error(s) across {len(report.experiments_audited)} audited experiment(s):",
        ]
        for idx, issue in enumerate(report.integrity_issues, start=1):
            lines.append(
                f"  [{idx}] experiment={issue.experiment} | path={issue.artifact_path} | type={issue.issue_type}\n"
                f"      expected : {issue.expected}\n"
                f"      actual   : {issue.actual}\n"
                f"      recovery : {issue.recovery_action}"
            )
        if not report.integrity_issues:
            for e in report.errors:
                lines.append(f"  - {e}")
        lines.append(
            "Pass --allow-unverified only if you explicitly want an UNVERIFIED diagnostic report."
        )
        super().__init__("\n".join(lines))


@dataclass
class RunProvenance:
    """Immutable provenance metadata for a single experiment execution."""

    schema_version: str
    run_id: str
    experiment_name: str
    suite_name: str
    status: str  # "running", "completed", "failed"
    provenance_origin: str  # "native" or "migrated_legacy"
    timestamp_utc: str
    completed_utc: str | None
    git_commit: str | None
    git_dirty: bool | None
    git_status_note: str
    seed: int | None
    device: str
    models: list[str] = field(default_factory=list)
    weights_versions: dict[str, str] = field(default_factory=dict)
    dataset: str = "unknown"
    dataset_fingerprint: str | None = None
    tf32_state: dict[str, Any] = field(default_factory=dict)
    precision_modes: list[str] = field(default_factory=list)
    measurement_protocol: dict[str, Any] = field(default_factory=dict)
    resolved_config: dict[str, Any] = field(default_factory=dict)
    hardware_summary: dict[str, Any] = field(default_factory=dict)
    software_summary: dict[str, Any] = field(default_factory=dict)
    artifacts: list[ArtifactRecord] = field(default_factory=list)
    error_message: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["artifacts"] = [asdict(a) for a in self.artifacts]
        return d

    def save(self, path: Path) -> None:
        write_json_canonical(path, self.to_dict(), atomic=True)


@dataclass
class ProvenanceValidationReport:
    """Result of auditing a results directory's suite manifest and artifacts (strictly read-only)."""

    is_valid: bool
    has_suite_manifest: bool
    experiments_audited: list[str] = field(default_factory=list)
    artifacts_checked: int = 0
    artifacts_verified: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    integrity_issues: list[IntegrityIssue] = field(default_factory=list)
    experiment_summaries: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["integrity_issues"] = [i.to_dict() for i in self.integrity_issues]
        return d


def _summarize_env(env: EnvironmentReport) -> tuple[dict[str, Any], dict[str, Any]]:
    hw = {
        "os_platform": env.os_platform,
        "cpu_model": env.cpu_model,
        "gpu_count": env.gpu_count,
        "gpus": [
            {
                "name": g.name,
                "total_memory_mb": g.total_memory_mb,
                "compute_capability": g.compute_capability,
            }
            for g in env.gpus
        ],
    }
    sw = {
        "python_version": env.python_version,
        "pytorch_version": env.pytorch_version,
        "torchvision_version": env.torchvision_version,
        "cuda_runtime_version": env.cuda_runtime_version,
        "cudnn_version": env.cudnn_version,
        "nvidia_driver_version": env.nvidia_driver_version,
        "onnxruntime_version": env.onnxruntime_version,
        "tensorrt_version": env.tensorrt_version,
    }
    return hw, sw


def load_suite_manifest(output_dir: Path) -> dict[str, Any]:
    """Load existing suite_manifest.json or return an empty v2 skeleton."""
    manifest_path = output_dir / SUITE_MANIFEST_FILENAME
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "updated_utc": utc_now_iso(),
        "experiments": {},
        "run_history": [],
    }


def save_suite_manifest(output_dir: Path, manifest: dict[str, Any]) -> Path:
    """Persist unified suite_manifest.json atomically in canonical UTF-8 LF format."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest["schema_version"] = PROVENANCE_SCHEMA_VERSION
    manifest["updated_utc"] = utc_now_iso()

    target = output_dir / SUITE_MANIFEST_FILENAME
    write_json_canonical(target, manifest, atomic=True)

    # Keep legacy manifest.json consistent with ALL completed experiments for backwards compatibility
    completed_exps = sorted(
        name
        for name, entry in manifest.get("experiments", {}).items()
        if entry.get("status") == "completed"
    )
    legacy = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "suite_manifest": SUITE_MANIFEST_FILENAME,
        "updated_utc": manifest["updated_utc"],
        "experiments_run": completed_exps,
        "active_run_ids": {
            name: entry.get("run_id")
            for name, entry in sorted(manifest.get("experiments", {}).items())
        },
    }
    write_json_canonical(output_dir / LEGACY_MANIFEST_FILENAME, legacy, atomic=True)
    return target


def begin_experiment_run(
    output_dir: Path,
    suite_name: str,
    experiment_name: str,
    device: str,
    seed: int,
    env: EnvironmentReport,
    resolved_config: dict[str, Any],
    measurement_protocol: dict[str, Any],
    models: list[str],
    dataset: str,
    precision_modes: list[str],
) -> tuple[RunProvenance, Path]:
    """Create an isolated run directory, write initial 'running' provenance, and register it."""
    run_id = generate_run_id(experiment_name)
    run_dir = output_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    env_path = run_dir / "environment.json"
    env.save(env_path)
    cfg_path = run_dir / "config_resolved.json"
    write_json_canonical(cfg_path, resolved_config)

    hw, sw = _summarize_env(env)
    prov = RunProvenance(
        schema_version=PROVENANCE_SCHEMA_VERSION,
        run_id=run_id,
        experiment_name=experiment_name,
        suite_name=suite_name,
        status="running",
        provenance_origin="native",
        timestamp_utc=utc_now_iso(),
        completed_utc=None,
        git_commit=env.git_commit,
        git_dirty=env.git_dirty,
        git_status_note=env.git_status_note,
        seed=seed,
        device=device,
        models=models,
        dataset=dataset,
        precision_modes=precision_modes,
        measurement_protocol=measurement_protocol,
        resolved_config=resolved_config,
        hardware_summary=hw,
        software_summary=sw,
        artifacts=[
            ArtifactRecord(
                role="environment",
                relative_path=f"runs/{run_id}/environment.json",
                run_relative_path="environment.json",
                size_bytes=env_path.stat().st_size,
                sha256=sha256_file(env_path),
            ),
            ArtifactRecord(
                role="config_resolved",
                relative_path=f"runs/{run_id}/config_resolved.json",
                run_relative_path="config_resolved.json",
                size_bytes=cfg_path.stat().st_size,
                sha256=sha256_file(cfg_path),
            ),
        ],
    )
    prov.save(run_dir / "provenance.json")

    # Record in run history immediately so interrupted runs remain traceable
    manifest = load_suite_manifest(output_dir)
    manifest.setdefault("run_history", []).append(
        {
            "run_id": run_id,
            "experiment_name": experiment_name,
            "status": "running",
            "timestamp_utc": prov.timestamp_utc,
            "provenance_path": f"runs/{run_id}/provenance.json",
        }
    )
    save_suite_manifest(output_dir, manifest)
    return prov, run_dir


def finalize_experiment_run(
    output_dir: Path,
    run_dir: Path,
    prov: RunProvenance,
    payload: dict[str, Any] | None,
    artifact_paths: list[tuple[str, Path, Path | None]],
    error: BaseException | None = None,
) -> RunProvenance:
    """Finalize run provenance as completed/failed and update suite_manifest without clobbering peers."""
    prov.completed_utc = utc_now_iso()

    if error is not None:
        prov.status = "failed"
        prov.error_message = f"{type(error).__name__}: {error}"
    else:
        prov.status = "completed"
        if payload is not None:
            if "tf32_state" in payload:
                prov.tf32_state = payload["tf32_state"]
            elif "reference_tf32_state" in payload:
                prov.tf32_state = payload["reference_tf32_state"]
            if "dataset_fingerprint" in payload:
                prov.dataset_fingerprint = str(payload["dataset_fingerprint"])
            weights: dict[str, str] = {}
            if "model_meta" in payload and isinstance(payload["model_meta"], dict):
                mm = payload["model_meta"]
                if "name" in mm and "weights_version" in mm:
                    weights[mm["name"]] = mm["weights_version"]
            for rec in payload.get("records", []):
                mm = rec.get("model_meta")
                if isinstance(mm, dict) and "name" in mm and "weights_version" in mm:
                    weights[mm["name"]] = mm["weights_version"]
            if weights:
                prov.weights_versions = weights

        for role, top_path, run_copy in artifact_paths:
            if top_path.exists():
                rel_top = top_path.relative_to(output_dir).as_posix()
                rel_run = (
                    run_copy.relative_to(run_dir).as_posix()
                    if run_copy is not None and run_copy.exists()
                    else None
                )
                prov.artifacts.append(
                    ArtifactRecord(
                        role=role,
                        relative_path=rel_top,
                        run_relative_path=rel_run,
                        size_bytes=top_path.stat().st_size,
                        sha256=sha256_file(top_path),
                    )
                )

    prov.save(run_dir / "provenance.json")

    manifest = load_suite_manifest(output_dir)
    for item in manifest.get("run_history", []):
        if item.get("run_id") == prov.run_id:
            item["status"] = prov.status
            item["completed_utc"] = prov.completed_utc
            break

    # Only promote completed runs to active experiment slots (failed runs never overwrite valid results!)
    if prov.status == "completed":
        primary_json = next(
            (a.relative_path for a in prov.artifacts if a.role == "raw_json"),
            None,
        )
        manifest.setdefault("experiments", {})[prov.experiment_name] = {
            "run_id": prov.run_id,
            "status": prov.status,
            "provenance_origin": prov.provenance_origin,
            "timestamp_utc": prov.timestamp_utc,
            "completed_utc": prov.completed_utc,
            "git_commit": prov.git_commit,
            "git_dirty": prov.git_dirty,
            "device": prov.device,
            "seed": prov.seed,
            "models": prov.models,
            "dataset": prov.dataset,
            "provenance_path": f"runs/{prov.run_id}/provenance.json",
            "primary_artifact": primary_json,
            "artifacts": [asdict(a) for a in prov.artifacts],
        }

    save_suite_manifest(output_dir, manifest)
    return prov


def migrate_legacy_results(output_dir: Path) -> dict[str, Any]:
    """Migrate pre-provenance A-F JSON/CSV files into suite_manifest.json honestly.

    Recovers ONLY evidence-backed fields directly present inside existing JSON/CSV files.
    Fields that cannot be verified from saved files (e.g., original git SHA or overwritten
    timestamps) are explicitly marked 'legacy_unknown' and NEVER fabricated.
    """
    manifest = load_suite_manifest(output_dir)
    legacy_env_path = output_dir / "environment.json"
    legacy_env = (
        json.loads(legacy_env_path.read_text(encoding="utf-8"))
        if legacy_env_path.exists()
        else {}
    )
    legacy_manifest_path = output_dir / LEGACY_MANIFEST_FILENAME
    legacy_manifest = (
        json.loads(legacy_manifest_path.read_text(encoding="utf-8"))
        if legacy_manifest_path.exists()
        else {}
    )

    known_files = [
        ("exp_a_batch_scaling", "exp_a_batch_scaling.json", "exp_a_batch_scaling.csv"),
        (
            "exp_b_precision_reliability",
            "exp_b_precision_reliability.json",
            "exp_b_precision_reliability.csv",
        ),
        ("exp_c_region_batching", "exp_c_region_batching.json", "exp_c_region_batching.csv"),
        ("exp_d_backend_comparison", "exp_d_backend_comparison.json", "exp_d_backend_comparison.csv"),
        ("exp_e_profiling", "exp_e_profiling.json", None),
        ("exp_f_adaptive_precision", "exp_f_adaptive_precision.json", "exp_f_adaptive_precision.csv"),
        ("exp_f2_region_workload", "exp_f2_region_workload.json", "exp_f2_region_workload.csv"),
    ]

    hw_summary = {
        "os_platform": legacy_env.get("os_platform", "legacy_unknown"),
        "cpu_model": legacy_env.get("cpu_model", "legacy_unknown"),
        "gpu_count": legacy_env.get("gpu_count"),
        "gpus": legacy_env.get("gpus", []),
    }
    sw_summary = {
        "python_version": legacy_env.get("python_version", "legacy_unknown"),
        "pytorch_version": legacy_env.get("pytorch_version", "legacy_unknown"),
        "torchvision_version": legacy_env.get("torchvision_version", "legacy_unknown"),
        "cuda_runtime_version": legacy_env.get("cuda_runtime_version", "legacy_unknown"),
        "cudnn_version": legacy_env.get("cudnn_version"),
        "nvidia_driver_version": legacy_env.get("nvidia_driver_version", "legacy_unknown"),
        "onnxruntime_version": legacy_env.get("onnxruntime_version", "legacy_unknown"),
        "tensorrt_version": legacy_env.get("tensorrt_version"),
    }

    last_legacy_exps = set(legacy_manifest.get("experiments_run", []))
    changed = False

    for exp_name, json_fname, csv_fname in known_files:
        if exp_name in manifest.get("experiments", {}):
            continue
        json_path = output_dir / json_fname
        if not json_path.exists():
            continue

        data = json.loads(json_path.read_text(encoding="utf-8"))
        records = data.get("records", [])

        models: list[str] = []
        weights: dict[str, str] = {}
        precisions: list[str] = []
        device = str(data.get("device", "legacy_unknown"))

        if "model" in data and isinstance(data["model"], str):
            models.append(data["model"])
        if "model_meta" in data and isinstance(data["model_meta"], dict):
            mm = data["model_meta"]
            if "name" in mm and "weights_version" in mm:
                weights[mm["name"]] = mm["weights_version"]
        if "precision" in data and isinstance(data["precision"], str):
            precisions.append(data["precision"])

        for rec in records:
            m = rec.get("model")
            if isinstance(m, str) and m not in models:
                models.append(m)
            p = rec.get("precision")
            if isinstance(p, str) and p not in precisions:
                precisions.append(p)
            d = rec.get("device")
            if isinstance(d, str) and device == "legacy_unknown":
                device = d
            mm = rec.get("model_meta")
            if isinstance(mm, dict) and "name" in mm and "weights_version" in mm:
                weights[mm["name"]] = mm["weights_version"]

        dataset = str(
            data.get(
                "dataset",
                data.get("dataset_provenance", {}).get("name", "legacy_unknown"),
            )
        )
        seed = data.get("dataset_provenance", {}).get("seed")
        tf32_state = data.get("tf32_state", data.get("reference_tf32_state", {}))

        ts = (
            str(legacy_env.get("timestamp_utc", "legacy_unknown"))
            if exp_name in last_legacy_exps
            else "legacy_unknown"
        )

        run_id = f"legacy_{exp_name}"
        run_dir = output_dir / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        artifacts: list[ArtifactRecord] = [
            ArtifactRecord(
                role="raw_json",
                relative_path=json_fname,
                run_relative_path=None,
                size_bytes=json_path.stat().st_size,
                sha256=sha256_file(json_path),
            )
        ]
        if csv_fname is not None and (output_dir / csv_fname).exists():
            csv_path = output_dir / csv_fname
            artifacts.append(
                ArtifactRecord(
                    role="summary_csv",
                    relative_path=csv_fname,
                    run_relative_path=None,
                    size_bytes=csv_path.stat().st_size,
                    sha256=sha256_file(csv_path),
                )
            )

        prov = RunProvenance(
            schema_version=PROVENANCE_SCHEMA_VERSION,
            run_id=run_id,
            experiment_name=exp_name,
            suite_name="legacy_migration",
            status="completed",
            provenance_origin="migrated_legacy",
            timestamp_utc=ts,
            completed_utc=ts,
            git_commit="legacy_unknown",
            git_dirty=None,
            git_status_note="legacy_pre_provenance_run",
            seed=int(seed) if isinstance(seed, int) else None,
            device=device,
            models=models,
            weights_versions=weights,
            dataset=dataset,
            tf32_state=tf32_state,
            precision_modes=precisions,
            measurement_protocol={"note": "Migrated from pre-v2 artifact; exact CLI flags not stored per-run."},
            resolved_config={},
            hardware_summary=hw_summary,
            software_summary=sw_summary,
            artifacts=artifacts,
            notes=(
                "Migrated from pre-provenance v1 result artifact. Unverified metadata "
                "(git_commit, per-run timestamp when overwritten) is explicitly labeled 'legacy_unknown'."
            ),
        )
        prov.save(run_dir / "provenance.json")

        manifest.setdefault("experiments", {})[exp_name] = {
            "run_id": run_id,
            "status": "completed",
            "provenance_origin": "migrated_legacy",
            "timestamp_utc": ts,
            "completed_utc": ts,
            "git_commit": "legacy_unknown",
            "git_dirty": None,
            "device": device,
            "seed": prov.seed,
            "models": models,
            "dataset": dataset,
            "provenance_path": f"runs/{run_id}/provenance.json",
            "primary_artifact": json_fname,
            "artifacts": [asdict(a) for a in artifacts],
        }
        manifest.setdefault("run_history", []).append(
            {
                "run_id": run_id,
                "experiment_name": exp_name,
                "status": "completed",
                "timestamp_utc": ts,
                "provenance_path": f"runs/{run_id}/provenance.json",
                "provenance_origin": "migrated_legacy",
            }
        )
        changed = True

    if changed or not (output_dir / SUITE_MANIFEST_FILENAME).exists():
        save_suite_manifest(output_dir, manifest)
    return manifest


def _is_pure_eol_equivalent(actual_bytes: bytes, recorded_sha: str, recorded_size: int | None) -> bool:
    """Return True iff actual_bytes matches recorded_sha directly or solely via CRLF <-> LF conversion."""
    actual_sha = sha256_bytes(actual_bytes)
    if actual_sha == recorded_sha and (recorded_size is None or len(actual_bytes) == recorded_size):
        return True
    lf_bytes = normalize_crlf_bytes_to_lf(actual_bytes)
    if sha256_bytes(lf_bytes) == recorded_sha and (recorded_size is None or len(lf_bytes) == recorded_size):
        return True
    crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
    return sha256_bytes(crlf_bytes) == recorded_sha and (
        recorded_size is None or len(crlf_bytes) == recorded_size
    )


def inventory_suite_artifacts(output_dir: Path) -> list[dict[str, Any]]:
    """Build a strictly read-only pre-migration inventory of all active registered artifacts."""
    manifest_path = output_dir / SUITE_MANIFEST_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Suite manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inventory: list[dict[str, Any]] = []

    for exp_name, entry in sorted(manifest.get("experiments", {}).items()):
        run_id = str(entry.get("run_id", ""))
        for art in entry.get("artifacts", []):
            rel = str(art.get("relative_path", ""))
            run_rel = art.get("run_relative_path")
            rec_size = int(art.get("size_bytes", -1))
            rec_sha = str(art.get("sha256", ""))
            art_path = output_dir / rel

            if not art_path.exists():
                inventory.append(
                    {
                        "experiment_name": exp_name,
                        "run_id": run_id,
                        "role": art.get("role", "unknown"),
                        "relative_path": rel,
                        "run_relative_path": run_rel,
                        "recorded_size": rec_size,
                        "actual_size": None,
                        "recorded_sha256": rec_sha,
                        "actual_sha256": None,
                        "line_ending_format": "MISSING",
                        "verification_status": "missing",
                        "migration_eligible": False,
                    }
                )
                continue

            raw = art_path.read_bytes()
            actual_size = len(raw)
            actual_sha = sha256_bytes(raw)
            eol = detect_line_endings(raw)
            exact_match = (actual_sha == rec_sha) and (actual_size == rec_size)
            eol_equiv = _is_pure_eol_equivalent(raw, rec_sha, rec_size)

            if exact_match and eol in {"LF", "NONE"}:
                status = "verified_canonical_lf"
                eligible = False
            elif eol_equiv:
                status = "eol_mismatch_only" if not exact_match else "verified_crlf_needs_lf"
                eligible = True
            else:
                status = "content_mismatch"
                eligible = False

            inventory.append(
                {
                    "experiment_name": exp_name,
                    "run_id": run_id,
                    "role": art.get("role", "unknown"),
                    "relative_path": rel,
                    "run_relative_path": run_rel,
                    "recorded_size": rec_size,
                    "actual_size": actual_size,
                    "recorded_sha256": rec_sha,
                    "actual_sha256": actual_sha,
                    "line_ending_format": eol,
                    "verification_status": status,
                    "migration_eligible": eligible,
                }
            )
    return inventory


def migrate_artifacts_to_canonical_lf(output_dir: Path) -> dict[str, Any]:
    """Safely and idempotently migrate CRLF-verified active artifacts to canonical LF bytes.

    Guarantees:
    - Refuses to migrate any artifact whose mismatch cannot be proved 100% due to CRLF vs LF.
    - Preserves exact text content byte-for-byte except '\\r\\n' -> '\\n' (no float re-rounding).
    - Preserves all historical timestamps, git_commit, git_dirty, legacy_unknown, and superseded runs.
    - Updates top-level artifacts, per-run artifact copies, active per-run provenance.json,
      suite_manifest.json, and legacy manifest.json consistently.
    - Idempotent: running a second time modifies 0 files.
    """
    manifest_path = output_dir / SUITE_MANIFEST_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Suite manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inventory = inventory_suite_artifacts(output_dir)

    blocked = [r for r in inventory if r["verification_status"] in {"missing", "content_mismatch"}]
    if blocked:
        return {
            "status": "aborted_unexplained_mismatch",
            "migrated_count": 0,
            "unchanged_count": len(inventory) - len(blocked),
            "blocked_artifacts": blocked,
            "files_modified": [],
        }

    migration_ts = utc_now_iso()
    files_modified: list[str] = []
    migrated_records: list[dict[str, Any]] = []
    manifest_dirty = False

    # Normalize top-level environment.json if it exists and has CRLF (not registered as experiment output)
    top_env_path = output_dir / "environment.json"
    if top_env_path.exists():
        raw_env = top_env_path.read_bytes()
        lf_env = normalize_crlf_bytes_to_lf(raw_env)
        if lf_env != raw_env:
            write_bytes_canonical(top_env_path, lf_env, atomic=True)
            files_modified.append("environment.json")

    for exp_name, entry in sorted(manifest.get("experiments", {}).items()):
        run_id = str(entry.get("run_id", ""))
        prov_rel = entry.get("provenance_path")
        if not prov_rel:
            continue
        prov_path = output_dir / prov_rel
        if not prov_path.exists():
            continue

        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        prov_raw = prov_path.read_bytes()
        prov_dirty = detect_line_endings(prov_raw) not in {"LF", "NONE"}

        new_entry_arts: list[dict[str, Any]] = []
        prov_arts_by_rel = {a.get("relative_path"): a for a in prov.get("artifacts", [])}
        exp_migrated_items: list[dict[str, Any]] = []

        for art in entry.get("artifacts", []):
            rel = str(art["relative_path"])
            run_rel = art.get("run_relative_path")
            art_path = output_dir / rel
            raw = art_path.read_bytes()
            lf_bytes = normalize_crlf_bytes_to_lf(raw)
            lf_size = len(lf_bytes)
            lf_sha = sha256_bytes(lf_bytes)

            old_size = int(art["size_bytes"])
            old_sha = str(art["sha256"])

            if raw != lf_bytes:
                write_bytes_canonical(art_path, lf_bytes, atomic=True)
                files_modified.append(rel)

            # Keep per-run copy identical in canonical LF bytes
            if run_rel is not None and not rel.startswith("runs/"):
                run_copy_path = output_dir / "runs" / run_id / str(run_rel)
                if run_copy_path.exists():
                    rc_raw = run_copy_path.read_bytes()
                    rc_lf = normalize_crlf_bytes_to_lf(rc_raw)
                    if rc_lf != lf_bytes:
                        raise RuntimeError(
                            f"Per-run copy content differs from top-level artifact for {exp_name}: {run_copy_path}"
                        )
                    if rc_raw != lf_bytes:
                        write_bytes_canonical(run_copy_path, lf_bytes, atomic=True)
                        files_modified.append(f"runs/{run_id}/{run_rel}")

            updated_art = dict(art)
            if old_size != lf_size or old_sha != lf_sha:
                updated_art["size_bytes"] = lf_size
                updated_art["sha256"] = lf_sha
                manifest_dirty = True
                prov_dirty = True
                rec_entry = {
                    "experiment": exp_name,
                    "run_id": run_id,
                    "relative_path": rel,
                    "pre_migration_size_bytes": old_size,
                    "pre_migration_sha256": old_sha,
                    "canonical_lf_size_bytes": lf_size,
                    "canonical_lf_sha256": lf_sha,
                }
                exp_migrated_items.append(rec_entry)
                migrated_records.append(rec_entry)

            new_entry_arts.append(updated_art)
            if rel in prov_arts_by_rel:
                prov_arts_by_rel[rel]["size_bytes"] = lf_size
                prov_arts_by_rel[rel]["sha256"] = lf_sha

        entry["artifacts"] = new_entry_arts

        if prov_dirty:
            if exp_migrated_items:
                prov["canonical_lf_migration"] = {
                    "migrated_utc": migration_ts,
                    "reason": "Normalized historical Windows CRLF bytes to canonical LF without modifying data content.",
                    "artifacts": exp_migrated_items,
                }
            write_json_canonical(prov_path, prov, atomic=True)
            files_modified.append(str(prov_rel))

    # Also check if suite_manifest.json or manifest.json themselves have CRLF bytes
    sm_raw = manifest_path.read_bytes()
    leg_path = output_dir / LEGACY_MANIFEST_FILENAME
    leg_needs_lf = leg_path.exists() and detect_line_endings(leg_path.read_bytes()) not in {"LF", "NONE"}
    if manifest_dirty or detect_line_endings(sm_raw) not in {"LF", "NONE"} or leg_needs_lf:
        if migrated_records:
            manifest["canonical_lf_migration"] = {
                "migrated_utc": migration_ts,
                "reason": "Normalized historical Windows CRLF artifact bytes to canonical UTF-8 LF for cross-platform SHA-256 verification.",
                "migrated_artifact_count": len(migrated_records),
                "artifacts": migrated_records,
            }
        save_suite_manifest(output_dir, manifest)
        files_modified.append(SUITE_MANIFEST_FILENAME)
        files_modified.append(LEGACY_MANIFEST_FILENAME)

    return {
        "status": "migrated" if files_modified else "already_canonical_noop",
        "migrated_count": len(migrated_records),
        "unchanged_count": len(inventory) - len(migrated_records),
        "blocked_artifacts": [],
        "files_modified": sorted(set(files_modified)),
    }


def validate_suite_manifest(output_dir: Path) -> ProvenanceValidationReport:
    """Strictly read-only audit of suite_manifest.json, per-run provenance, sizes, and SHA-256 checksums."""
    manifest_path = output_dir / SUITE_MANIFEST_FILENAME
    if not manifest_path.exists():
        return ProvenanceValidationReport(
            is_valid=False,
            has_suite_manifest=False,
            warnings=[
                "suite_manifest.json not found; falling back to legacy file discovery without checksum verification."
            ],
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    experiments = manifest.get("experiments", {})
    warnings: list[str] = []
    errors: list[str] = []
    issues: list[IntegrityIssue] = []
    summaries: dict[str, dict[str, Any]] = {}

    devices_seen: set[str] = set()
    commits_seen: set[str] = set()
    pytorch_seen: set[str] = set()
    artifacts_checked = 0
    artifacts_verified = 0

    def _record_issue(issue: IntegrityIssue) -> None:
        issues.append(issue)
        errors.append(issue.detail)

    # Check run history for interrupted ("running") or failed runs (historical warning, non-blocking)
    for hist in manifest.get("run_history", []):
        st = hist.get("status")
        if st == "running":
            warnings.append(
                f"Interrupted run detected in history: run_id={hist.get('run_id')} ({hist.get('experiment_name')})"
            )
        elif st == "failed":
            warnings.append(
                f"Failed run recorded in history: run_id={hist.get('run_id')} ({hist.get('experiment_name')})"
            )

    for exp_name, entry in sorted(experiments.items()):
        active_run_id = entry.get("run_id")
        prov_rel = entry.get("provenance_path")
        prov_path = output_dir / prov_rel if prov_rel else None
        if prov_path is None or not prov_path.exists():
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=str(prov_rel or "<missing>"),
                    issue_type="invalid_run_ref",
                    expected=f"Existing provenance.json for active run_id={active_run_id}",
                    actual="File missing",
                    recovery_action=(
                        f"Restore runs/{active_run_id}/provenance.json from git/backup or re-run {exp_name}."
                    ),
                    detail=f"Missing provenance record for {exp_name}: {prov_rel}",
                )
            )
            continue

        prov = json.loads(prov_path.read_text(encoding="utf-8"))

        # Verify active run reference consistency
        if prov.get("run_id") != active_run_id or prov.get("experiment_name") != exp_name:
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=str(prov_rel),
                    issue_type="invalid_run_ref",
                    expected=f"run_id={active_run_id}, experiment_name={exp_name}",
                    actual=f"run_id={prov.get('run_id')}, experiment_name={prov.get('experiment_name')}",
                    recovery_action=(
                        f"Repair suite_manifest.json active pointer for {exp_name} or re-run the experiment."
                    ),
                    detail=(
                        f"Invalid active run reference for {exp_name}: suite_manifest points to "
                        f"run_id={active_run_id}, but {prov_rel} belongs to "
                        f"({prov.get('experiment_name')}, {prov.get('run_id')})."
                    ),
                )
            )

        if prov.get("status") != "completed":
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=str(prov_rel),
                    issue_type="invalid_run_ref",
                    expected="status='completed'",
                    actual=f"status={prov.get('status')!r}",
                    recovery_action=f"Re-run {exp_name} cleanly so only a completed run is active.",
                    detail=f"Active run for {exp_name} ({active_run_id}) has non-completed status={prov.get('status')!r}.",
                )
            )

        origin = prov.get("provenance_origin", "unknown")
        if origin == "migrated_legacy":
            warnings.append(
                f"{exp_name} uses migrated legacy provenance (run_id={prov.get('run_id')}); "
                "original git commit and pre-migration flags are marked legacy_unknown."
            )

        commit = prov.get("git_commit")
        if commit and commit != "legacy_unknown":
            commits_seen.add(str(commit))
        if prov.get("git_dirty") is True:
            warnings.append(f"{exp_name} ({prov.get('run_id')}) was executed on a dirty git working tree.")

        dev = prov.get("device")
        if dev and dev != "legacy_unknown":
            devices_seen.add(str(dev))

        pt_ver = prov.get("software_summary", {}).get("pytorch_version")
        if pt_ver and pt_ver != "legacy_unknown":
            pytorch_seen.add(str(pt_ver))

        # Cross-check artifact mapping between suite_manifest.json and per-run provenance.json
        entry_arts = entry.get("artifacts", [])
        prov_arts = prov.get("artifacts", [])
        entry_map = {
            a.get("relative_path"): (a.get("size_bytes"), a.get("sha256")) for a in entry_arts
        }
        prov_map = {
            a.get("relative_path"): (a.get("size_bytes"), a.get("sha256")) for a in prov_arts
        }
        if entry_map != prov_map:
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=str(prov_rel),
                    issue_type="inconsistent_mapping",
                    expected=f"Manifest artifacts matching {prov_rel} ({len(prov_map)} entries)",
                    actual=f"Manifest has {len(entry_map)} entries differing from provenance.json",
                    recovery_action=(
                        f"Synchronize suite_manifest.json and {prov_rel} from a clean checkout or re-run {exp_name}."
                    ),
                    detail=(
                        f"Inconsistent artifact mapping for {exp_name}: suite_manifest.json does not "
                        f"match {prov_rel}."
                    ),
                )
            )

        # Verify primary_artifact reference
        primary_art = entry.get("primary_artifact")
        if not primary_art or primary_art not in entry_map:
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=str(primary_art or "<none>"),
                    issue_type="inconsistent_mapping",
                    expected="Registered primary_artifact listed in artifacts",
                    actual=f"primary_artifact={primary_art!r}",
                    recovery_action=f"Restore primary_artifact mapping for {exp_name} or re-run it.",
                    detail=f"Invalid primary_artifact mapping for {exp_name}: {primary_art!r}.",
                )
            )

        # Verify every declared artifact exists and matches BOTH size_bytes AND sha256 (plus per-run copy)
        missing_arts: list[str] = []
        drifted_arts: list[str] = []
        for art in entry_arts:
            artifacts_checked += 1
            rel = art.get("relative_path")
            run_rel = art.get("run_relative_path")
            expected_size = art.get("size_bytes")
            expected_sha = art.get("sha256")
            art_path = output_dir / rel if rel else None

            if art_path is None or not art_path.exists():
                missing_arts.append(str(rel))
                _record_issue(
                    IntegrityIssue(
                        experiment=exp_name,
                        artifact_path=str(rel),
                        issue_type="missing_artifact",
                        expected=f"size={expected_size} bytes, sha256={str(expected_sha)[:12]}...",
                        actual="File missing",
                        recovery_action=f"Restore {rel} from git/archive or re-run {exp_name}.",
                        detail=f"Missing artifact for {exp_name}: {rel}",
                    )
                )
                continue

            actual_bytes = art_path.read_bytes()
            actual_size = len(actual_bytes)
            actual_sha = sha256_bytes(actual_bytes)
            art_ok = True

            if expected_size is not None and actual_size != int(expected_size):
                art_ok = False
                drifted_arts.append(str(rel))
                eol_hint = ""
                if expected_sha and _is_pure_eol_equivalent(actual_bytes, str(expected_sha), int(expected_size)):
                    eol_hint = (
                        " (Bytes differ only by CRLF/LF line endings; re-checkout with repo .gitattributes "
                        "or run canonical LF migration.)"
                    )
                _record_issue(
                    IntegrityIssue(
                        experiment=exp_name,
                        artifact_path=str(rel),
                        issue_type="size_mismatch",
                        expected=f"{expected_size} bytes",
                        actual=f"{actual_size} bytes (eol={detect_line_endings(actual_bytes)})",
                        recovery_action=(
                            f"Restore unmodified {rel} from git or re-run {exp_name}.{eol_hint}"
                        ),
                        detail=(
                            f"Artifact size mismatch for {exp_name} ({rel}): "
                            f"expected {expected_size} bytes, got {actual_size} bytes.{eol_hint}"
                        ),
                    )
                )

            if expected_sha and actual_sha != expected_sha:
                art_ok = False
                if str(rel) not in drifted_arts:
                    drifted_arts.append(str(rel))
                eol_hint = ""
                if _is_pure_eol_equivalent(
                    actual_bytes, str(expected_sha), int(expected_size) if expected_size is not None else None
                ):
                    eol_hint = (
                        " (Bytes differ only by CRLF/LF line endings; check git eol settings / .gitattributes.)"
                    )
                _record_issue(
                    IntegrityIssue(
                        experiment=exp_name,
                        artifact_path=str(rel),
                        issue_type="checksum_mismatch",
                        expected=f"sha256={expected_sha}",
                        actual=f"sha256={actual_sha}",
                        recovery_action=(
                            f"Inspect git diff for {rel}, restore the committed file, or re-run {exp_name}.{eol_hint}"
                        ),
                        detail=(
                            f"Stale/modified artifact checksum mismatch for {exp_name} ({rel}): "
                            f"expected {expected_sha[:12]}, got {actual_sha[:12]}.{eol_hint}"
                        ),
                    )
                )

            # Verify per-run copy consistency whenever a separate run copy is recorded
            if run_rel is not None and rel and not str(rel).startswith("runs/"):
                run_copy_rel = f"runs/{active_run_id}/{run_rel}"
                run_copy_path = output_dir / run_copy_rel
                if not run_copy_path.exists():
                    art_ok = False
                    missing_arts.append(run_copy_rel)
                    _record_issue(
                        IntegrityIssue(
                            experiment=exp_name,
                            artifact_path=run_copy_rel,
                            issue_type="missing_artifact",
                            expected=f"Per-run copy matching {rel} (sha256={str(expected_sha)[:12]}...)",
                            actual="Per-run copy missing",
                            recovery_action=f"Restore {run_copy_rel} from git or re-run {exp_name}.",
                            detail=f"Missing per-run artifact copy for {exp_name}: {run_copy_rel}",
                        )
                    )
                else:
                    rc_bytes = run_copy_path.read_bytes()
                    rc_size = len(rc_bytes)
                    rc_sha = sha256_bytes(rc_bytes)
                    if (expected_size is not None and rc_size != int(expected_size)) or (
                        expected_sha and rc_sha != expected_sha
                    ):
                        art_ok = False
                        drifted_arts.append(run_copy_rel)
                        _record_issue(
                            IntegrityIssue(
                                experiment=exp_name,
                                artifact_path=run_copy_rel,
                                issue_type="run_copy_mismatch",
                                expected=f"size={expected_size}, sha256={str(expected_sha)[:12]}...",
                                actual=f"size={rc_size}, sha256={rc_sha[:12]}...",
                                recovery_action=(
                                    f"Restore {run_copy_rel} so per-run and top-level artifacts match."
                                ),
                                detail=(
                                    f"Per-run copy mismatch for {exp_name} ({run_copy_rel}): "
                                    f"expected size={expected_size}/sha={str(expected_sha)[:12]}, "
                                    f"got size={rc_size}/sha={rc_sha[:12]}."
                                ),
                            )
                        )

            if art_ok:
                artifacts_verified += 1

        summaries[exp_name] = {
            "run_id": prov.get("run_id"),
            "status": prov.get("status"),
            "provenance_origin": origin,
            "timestamp_utc": prov.get("timestamp_utc"),
            "git_commit": commit,
            "git_dirty": prov.get("git_dirty"),
            "device": dev,
            "seed": prov.get("seed"),
            "dataset": prov.get("dataset"),
            "missing_artifacts": missing_arts,
            "drifted_artifacts": drifted_arts,
        }

    if len(devices_seen) > 1:
        warnings.append(f"Incompatible devices across experiments in suite: {sorted(devices_seen)}")
    if len(commits_seen) > 1:
        warnings.append(
            f"Multiple git commits represented across active experiments: {sorted(commits_seen)}"
        )
    if len(pytorch_seen) > 1:
        warnings.append(
            f"Multiple PyTorch versions detected across active experiments: {sorted(pytorch_seen)}"
        )

    return ProvenanceValidationReport(
        is_valid=(len(errors) == 0),
        has_suite_manifest=True,
        experiments_audited=sorted(experiments.keys()),
        artifacts_checked=artifacts_checked,
        artifacts_verified=artifacts_verified,
        warnings=warnings,
        errors=errors,
        integrity_issues=issues,
        experiment_summaries=summaries,
    )


def _stdlib_cli(argv: list[str] | None = None) -> int:
    """Zero-dependency CLI entrypoint (`python -m vision_bench.provenance`) for lightweight CI."""
    parser = argparse.ArgumentParser(
        prog="python -m vision_bench.provenance",
        description="Read-only cross-platform artifact integrity audit (stdlib-only).",
    )
    parser.add_argument("--input", required=True, type=str, help="Results directory to audit.")
    parser.add_argument(
        "--migrate-legacy",
        action="store_true",
        help="Migrate pre-v2 results into suite_manifest.json.",
    )
    parser.add_argument(
        "--migrate-lf",
        action="store_true",
        help="Safely migrate verified CRLF artifacts to canonical LF bytes (idempotent).",
    )
    args = parser.parse_args(argv)
    in_dir = Path(args.input)

    if args.migrate_legacy:
        migrate_legacy_results(in_dir)
        print(f"Migrated legacy artifacts into {in_dir / SUITE_MANIFEST_FILENAME}")
    if args.migrate_lf:
        res = migrate_artifacts_to_canonical_lf(in_dir)
        print(
            f"Canonical LF migration status={res['status']} "
            f"migrated={res['migrated_count']} unchanged={res['unchanged_count']} "
            f"files_modified={len(res['files_modified'])}"
        )
        if res["blocked_artifacts"]:
            for b in res["blocked_artifacts"]:
                print(
                    f"  BLOCKED: {b['experiment_name']} ({b['relative_path']}): {b['verification_status']}"
                )
            return 2

    audit = validate_suite_manifest(in_dir)
    print(
        f"Provenance valid={audit.is_valid} manifest={audit.has_suite_manifest} "
        f"verified={audit.artifacts_verified}/{audit.artifacts_checked}"
    )
    print(f"Experiments audited ({len(audit.experiments_audited)}): {', '.join(audit.experiments_audited)}")
    for w in audit.warnings:
        print(f"  WARNING: {w}")
    for e in audit.errors:
        print(f"  ERROR: {e}")
    return 0 if audit.is_valid else 2


if __name__ == "__main__":
    sys.exit(_stdlib_cli())
