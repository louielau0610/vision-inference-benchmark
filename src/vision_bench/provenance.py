"""Experiment provenance tracking, incremental suite manifests, and legacy migration."""

from __future__ import annotations

import datetime
import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vision_bench.env_info import EnvironmentReport
from vision_bench.logging_utils import get_logger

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


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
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

    role: str  # e.g., "raw_json", "summary_csv", "environment", "config"
    relative_path: str
    run_relative_path: str | None
    size_bytes: int
    sha256: str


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
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


@dataclass
class ProvenanceValidationReport:
    """Result of auditing a results directory's suite manifest and artifacts."""

    is_valid: bool
    has_suite_manifest: bool
    experiments_audited: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    experiment_summaries: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    """Persist unified suite_manifest.json atomically (and update legacy manifest summary)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest["schema_version"] = PROVENANCE_SCHEMA_VERSION
    manifest["updated_utc"] = utc_now_iso()

    target = output_dir / SUITE_MANIFEST_FILENAME
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(target)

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
    (output_dir / LEGACY_MANIFEST_FILENAME).write_text(
        json.dumps(legacy, indent=2), encoding="utf-8"
    )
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
    cfg_path.write_text(json.dumps(resolved_config, indent=2), encoding="utf-8")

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
            # Extract observed model weight versions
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
    # Update matching run_history entry
    for item in manifest.get("run_history", []):
        if item.get("run_id") == prov.run_id:
            item["status"] = prov.status
            item["completed_utc"] = prov.completed_utc
            break

    # Only promote completed runs to active experiment slots (failed runs do not overwrite valid results!)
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
    """Migrate pre-provenance A-E JSON/CSV files into suite_manifest.json honestly.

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

    for exp_name, json_fname, csv_fname in known_files:
        # Never overwrite an already-tracked native or previously migrated entry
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

        # Only attribute legacy environment.json timestamp if this experiment was in the last legacy manifest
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

    save_suite_manifest(output_dir, manifest)
    return manifest


def validate_suite_manifest(output_dir: Path) -> ProvenanceValidationReport:
    """Audit suite_manifest.json for missing files, checksum drift, stale/mixed runs, or interrupted jobs."""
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
    summaries: dict[str, dict[str, Any]] = {}

    devices_seen: set[str] = set()
    commits_seen: set[str] = set()
    pytorch_seen: set[str] = set()

    # Check run history for interrupted ("running") or failed runs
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
        prov_rel = entry.get("provenance_path")
        prov_path = output_dir / prov_rel if prov_rel else None
        if prov_path is None or not prov_path.exists():
            errors.append(f"Missing provenance record for {exp_name}: {prov_rel}")
            continue

        prov = json.loads(prov_path.read_text(encoding="utf-8"))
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

        # Verify every declared artifact exists and matches SHA-256
        missing_arts = []
        drifted_arts = []
        for art in entry.get("artifacts", []):
            rel = art.get("relative_path")
            art_path = output_dir / rel if rel else None
            if art_path is None or not art_path.exists():
                missing_arts.append(str(rel))
                errors.append(f"Missing artifact for {exp_name}: {rel}")
            else:
                expected_sha = art.get("sha256")
                actual_sha = sha256_file(art_path)
                if expected_sha and actual_sha != expected_sha:
                    drifted_arts.append(str(rel))
                    errors.append(
                        f"Stale/modified artifact checksum mismatch for {exp_name} ({rel}): "
                        f"expected {expected_sha[:12]}, got {actual_sha[:12]}"
                    )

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
        warnings.append(
            f"Incompatible devices across experiments in suite: {sorted(devices_seen)}"
        )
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
        warnings=warnings,
        errors=errors,
        experiment_summaries=summaries,
    )
