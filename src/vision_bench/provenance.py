"""Stdlib-only experiment provenance tracking, strict integrity auditing, and two-phase LF migration."""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import re
import sys
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vision_bench.io_utils import (
    detect_line_endings,
    normalize_crlf_bytes_to_lf,
    serialize_json_canonical,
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
SUPPORTED_SCHEMA_VERSIONS = frozenset({"2.0"})
VALID_PROVENANCE_ORIGINS = frozenset({"native", "migrated_legacy"})
SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
LEGACY_16HEX_RE = re.compile(r"^[0-9a-fA-F]{16}$")

ARRAY_FINGERPRINT_FORMAT_V2 = "sha256_dtype_shape_c_contiguous_v2"
LEGACY_G6_LOGITS_FINGERPRINT_FORMAT = "legacy_prefix_32bytes_sha256_16hex_v1"
PROTECTED_HISTORICAL_SUBDIRS: tuple[str, ...] = (
    "full_gpu",
    "baseline_stability",
    "baseline_stability_g6",
    "linux_docker_validation",
)


def assert_not_protected_historical_dir(
    output_dir: Path,
    *,
    repo_root: Path | None = None,
) -> None:
    """Refuse accidental writes into published historical benchmark suites unless explicitly allowed."""
    if os.environ.get("VISION_BENCH_ALLOW_HISTORICAL_WRITE") == "1":
        return
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    try:
        resolved_out = output_dir.resolve()
    except OSError:
        resolved_out = output_dir.absolute()

    for subdir in PROTECTED_HISTORICAL_SUBDIRS:
        protected = (root / "results" / subdir).resolve()
        if resolved_out == protected or protected in resolved_out.parents:
            raise PermissionError(
                f"Refusing to write into protected historical results directory '{output_dir}' "
                f"(matches '{protected}'). Use an isolated output directory (e.g. results/custom_run) "
                "or set VISION_BENCH_ALLOW_HISTORICAL_WRITE=1 only for intentional archival updates."
            )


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


def fingerprint_ndarray(arr: Any) -> str:
    """Compute a full-array 64-hex SHA-256 digest covering dtype, shape, and all elements.

    Normalizes array layout to C-contiguous order and canonical little-endian byte order
    for multi-byte scalar dtypes so identical logical arrays yield identical digests
    across memory layouts and platforms. Imports NumPy lazily so provenance auditing
    remains stdlib-only when NumPy is not installed.
    """
    import numpy as np

    a = np.asarray(arr)
    if a.dtype.itemsize > 1 and a.dtype.byteorder in (">", "="):
        canonical_dtype = a.dtype.newbyteorder("<")
    else:
        canonical_dtype = a.dtype
    c_arr = np.ascontiguousarray(a, dtype=canonical_dtype)

    header = json.dumps(
        {
            "format": ARRAY_FINGERPRINT_FORMAT_V2,
            "dtype": canonical_dtype.str,
            "shape": list(c_arr.shape),
            "order": "C",
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    h = hashlib.sha256()
    h.update(header)
    h.update(b"\x00")
    h.update(c_arr.tobytes(order="C"))
    return h.hexdigest()


def classify_logits_fingerprint(record: dict[str, Any]) -> dict[str, Any]:
    """Classify a run record's logits_fingerprint format and coverage scope (v2 full-array vs legacy prefix)."""
    fp = record.get("logits_fingerprint")
    fmt = record.get("logits_fingerprint_format")
    if fmt == ARRAY_FINGERPRINT_FORMAT_V2 and _is_valid_sha256(fp):
        return {
            "format": ARRAY_FINGERPRINT_FORMAT_V2,
            "is_full_array_sha256": True,
            "is_legacy_prefix": False,
            "coverage_scope": "full_array_dtype_shape_c_contiguous_sha256",
            "fingerprint": fp,
        }
    if fmt is None and isinstance(fp, str) and bool(LEGACY_16HEX_RE.match(fp)):
        return {
            "format": LEGACY_G6_LOGITS_FINGERPRINT_FORMAT,
            "is_full_array_sha256": False,
            "is_legacy_prefix": True,
            "coverage_scope": "first_32_bytes_only_legacy_prefix_16hex",
            "note": (
                "Historical Phase 2.1 fingerprint hashed only the first 32 raw bytes "
                "(8 float32 elements) of the logits array. Full-array numerical parity "
                "was still verified at runtime via np.array_equal/np.abs on the complete array."
            ),
            "fingerprint": fp,
        }
    return {
        "format": str(fmt) if fmt is not None else "unknown",
        "is_full_array_sha256": False,
        "is_legacy_prefix": False,
        "coverage_scope": "unrecognized_or_missing",
        "fingerprint": fp,
    }


def _is_valid_size_bytes(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(SHA256_HEX_RE.match(val))


def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _safe_load_json_dict(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read and parse a JSON object file without raising unhandled tracebacks."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, f"Unable to read file ({type(exc).__name__}: {exc})"
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON syntax at line {exc.lineno}, col {exc.colno}: {exc.msg}"
    if not isinstance(obj, dict):
        return None, f"Expected top-level JSON object, got {type(obj).__name__}"
    return obj, None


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
    issue_type: str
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
            "Pass --allow-unverified only if you explicitly want an UNVERIFIED diagnostic report "
            "(written to report_unverified.md without overwriting verified formal reports)."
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
    deployment_context: dict[str, Any] = field(default_factory=dict)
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
    unregistered_artifacts: list[str] = field(default_factory=list)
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
        "onnxruntime_package": getattr(env, "onnxruntime_package", None),
        "onnxruntime_providers": list(getattr(env, "onnxruntime_providers", []) or []),
        "nvml_version": getattr(env, "nvml_version", None),
        "tensorrt_version": env.tensorrt_version,
    }
    return hw, sw


def _build_deployment_context(
    env: EnvironmentReport,
    *,
    requested_device: str | None,
    effective_device: str,
    resolved_config: dict[str, Any],
) -> dict[str, Any]:
    """Build cleanly separated build-time vs runtime provenance context (zero secrets/tokens)."""
    bm = dict(getattr(env, "build_metadata", {}) or {})
    crt = dict(getattr(env, "container_runtime", {}) or {})
    pkgs = dict(getattr(env, "resolved_packages", {}) or {})

    req_backends: list[str] = []
    for section in resolved_config.values():
        if isinstance(section, dict) and isinstance(section.get("backends"), list):
            req_backends.extend(str(b) for b in section["backends"])
    if not req_backends:
        req_backends = ["pytorch_eager"]

    return {
        "build_metadata": {
            "available": bool(bm.get("available", False)),
            "image_tag": bm.get("image_tag") or "unavailable",
            "image_variant": bm.get("image_variant") or "unavailable",
            "base_image": bm.get("base_image") or "unavailable",
            "constraints_file": bm.get("constraints_file") or "unavailable",
            "constraints_sha256": bm.get("constraints_sha256") or "unavailable",
            "build_date_utc": bm.get("build_date_utc") or "unavailable",
            "source_git_commit": bm.get("source_git_commit"),
            "source_git_dirty": bm.get("source_git_dirty"),
            "source_git_branch": bm.get("source_git_branch"),
        },
        "runtime_metadata": {
            "in_container": bool(crt.get("in_container", False)),
            "container_runtime": crt.get("runtime_indicator", "unknown"),
            "uid": crt.get("uid"),
            "gid": crt.get("gid"),
            "non_root": crt.get("non_root"),
            "requested_device": requested_device or effective_device,
            "effective_device": effective_device,
            "requested_backends": sorted(set(req_backends)),
            "effective_backends": [],
            "resolved_packages": pkgs,
        },
    }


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


def _build_legacy_manifest_dict(manifest: dict[str, Any]) -> dict[str, Any]:
    completed_exps = sorted(
        name
        for name, entry in manifest.get("experiments", {}).items()
        if isinstance(entry, dict) and entry.get("status") == "completed"
    )
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "suite_manifest": SUITE_MANIFEST_FILENAME,
        "updated_utc": manifest["updated_utc"],
        "experiments_run": completed_exps,
        "active_run_ids": {
            name: entry.get("run_id")
            for name, entry in sorted(manifest.get("experiments", {}).items())
            if isinstance(entry, dict)
        },
    }


def save_suite_manifest(output_dir: Path, manifest: dict[str, Any]) -> Path:
    """Persist unified suite_manifest.json atomically in canonical UTF-8 LF format."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest["schema_version"] = PROVENANCE_SCHEMA_VERSION
    manifest["updated_utc"] = utc_now_iso()

    target = output_dir / SUITE_MANIFEST_FILENAME
    write_json_canonical(target, manifest, atomic=True)
    write_json_canonical(
        output_dir / LEGACY_MANIFEST_FILENAME,
        _build_legacy_manifest_dict(manifest),
        atomic=True,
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
    *,
    requested_device: str | None = None,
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
    deploy_ctx = _build_deployment_context(
        env,
        requested_device=requested_device,
        effective_device=device,
        resolved_config=resolved_config,
    )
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
        deployment_context=deploy_ctx,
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

            # Record effective backends actually executed by the experiment payload
            eff_backends: set[str] = set()
            for rec in payload.get("records", []):
                if not isinstance(rec, dict):
                    continue
                b_name = rec.get("backend")
                if b_name and rec.get("status", "ok") == "ok":
                    eff_p = (
                        rec.get("actual_provider")
                        or rec.get("effective_provider")
                        or rec.get("actual_backend")
                    )
                    eff_backends.add(f"{b_name}({eff_p})" if eff_p else str(b_name))
            if not eff_backends:
                eff_backends.add("pytorch_eager")
            if isinstance(prov.deployment_context, dict):
                rt_meta = prov.deployment_context.setdefault("runtime_metadata", {})
                rt_meta["effective_backends"] = sorted(eff_backends)
                if "device" in payload and payload["device"]:
                    rt_meta["effective_device"] = str(payload["device"])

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
    """Migrate pre-provenance A-F JSON/CSV files into suite_manifest.json honestly."""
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


def _artifact_tuple(art: dict[str, Any]) -> tuple[Any, Any, Any, Any, Any]:
    return (
        art.get("role"),
        art.get("relative_path"),
        art.get("run_relative_path"),
        art.get("size_bytes"),
        art.get("sha256"),
    )


def inventory_suite_artifacts(output_dir: Path) -> list[dict[str, Any]]:
    """Build a strictly read-only pre-migration inventory of all active registered artifacts."""
    manifest_path = output_dir / SUITE_MANIFEST_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Suite manifest not found: {manifest_path}")
    manifest, err = _safe_load_json_dict(manifest_path)
    if manifest is None:
        raise ValueError(f"Corrupted suite manifest ({manifest_path}): {err}")

    inventory: list[dict[str, Any]] = []
    for exp_name, entry in sorted(manifest.get("experiments", {}).items()):
        if not isinstance(entry, dict):
            continue
        run_id = str(entry.get("run_id", ""))
        for art in entry.get("artifacts", []):
            if not isinstance(art, dict):
                continue
            rel = str(art.get("relative_path", ""))
            run_rel = art.get("run_relative_path")
            rec_size = art.get("size_bytes")
            rec_sha = art.get("sha256")
            art_path = output_dir / rel if rel else None

            if art_path is None or not art_path.exists():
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

            if not _is_valid_size_bytes(rec_size) or not _is_valid_sha256(rec_sha):
                status = "invalid_metadata"
                eligible = False
            else:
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
    """Two-phase canonical LF migration: read-only preflight followed by controlled commit.

    Phase 1 (Read-Only Preflight):
      Inspects every active experiment, top-level file, per-run copy, provenance.json,
      artifact mapping, size/SHA-256, and EOL-only equivalence BEFORE writing any bytes.
      If any check fails, aborts immediately with files_modified=[] and migrated_count=0.

    Phase 2 (Controlled Commit):
      Writes planned files via temp files + atomic per-file Path.replace(), with best-effort
      restoration from pre-commit snapshots if an OS write error occurs mid-commit.
      (Per-file atomic replace + rollback lowers risk of partial state, though it is not
      an OS-level multi-file ACID transaction.)
    """
    manifest_path = output_dir / SUITE_MANIFEST_FILENAME
    if not manifest_path.exists():
        return {
            "status": "aborted_preflight_failed",
            "migrated_count": 0,
            "unchanged_count": 0,
            "blocked_artifacts": [
                {
                    "experiment_name": "<suite>",
                    "relative_path": SUITE_MANIFEST_FILENAME,
                    "verification_status": "missing_manifest",
                    "detail": f"Suite manifest not found: {manifest_path}",
                }
            ],
            "files_modified": [],
        }

    manifest, manifest_err = _safe_load_json_dict(manifest_path)
    if manifest is None:
        return {
            "status": "aborted_preflight_failed",
            "migrated_count": 0,
            "unchanged_count": 0,
            "blocked_artifacts": [
                {
                    "experiment_name": "<suite>",
                    "relative_path": SUITE_MANIFEST_FILENAME,
                    "verification_status": "corrupted_manifest",
                    "detail": str(manifest_err),
                }
            ],
            "files_modified": [],
        }

    experiments = manifest.get("experiments")
    if not isinstance(experiments, dict) or not experiments:
        return {
            "status": "aborted_preflight_failed",
            "migrated_count": 0,
            "unchanged_count": 0,
            "blocked_artifacts": [
                {
                    "experiment_name": "<suite>",
                    "relative_path": SUITE_MANIFEST_FILENAME,
                    "verification_status": "empty_experiments",
                    "detail": "suite_manifest.json contains no active experiments.",
                }
            ],
            "files_modified": [],
        }

    # =========================================================================
    # PHASE 1: STRICTLY READ-ONLY PREFLIGHT & IN-MEMORY WRITE PLAN
    # =========================================================================
    blocked: list[dict[str, Any]] = []
    write_plan: list[tuple[Path, str, bytes]] = []  # (abs_path, rel_label, target_bytes)
    migrated_records: list[dict[str, Any]] = []
    total_active_artifacts = 0
    migration_ts = utc_now_iso()

    # Work on a deep copy of manifest so nothing mutates before commit
    new_manifest = json.loads(json.dumps(manifest))
    manifest_dirty = False

    # Optional top-level environment.json normalization
    top_env_path = output_dir / "environment.json"
    if top_env_path.exists():
        raw_env = top_env_path.read_bytes()
        lf_env = normalize_crlf_bytes_to_lf(raw_env)
        if lf_env != raw_env:
            write_plan.append((top_env_path, "environment.json", lf_env))

    for exp_name, entry in sorted(new_manifest["experiments"].items()):
        if not isinstance(entry, dict):
            blocked.append(
                {
                    "experiment_name": exp_name,
                    "relative_path": SUITE_MANIFEST_FILENAME,
                    "verification_status": "invalid_entry",
                    "detail": "Experiment entry is not a JSON object.",
                }
            )
            continue

        run_id = entry.get("run_id")
        prov_rel = entry.get("provenance_path")
        if not _is_nonempty_str(run_id) or not _is_nonempty_str(prov_rel):
            blocked.append(
                {
                    "experiment_name": exp_name,
                    "relative_path": str(prov_rel or SUITE_MANIFEST_FILENAME),
                    "verification_status": "invalid_run_ref",
                    "detail": "Missing run_id or provenance_path.",
                }
            )
            continue

        prov_path = output_dir / str(prov_rel)
        if not prov_path.exists():
            blocked.append(
                {
                    "experiment_name": exp_name,
                    "relative_path": str(prov_rel),
                    "verification_status": "missing_provenance",
                    "detail": f"Active provenance file missing: {prov_rel}",
                }
            )
            continue

        prov, prov_err = _safe_load_json_dict(prov_path)
        if prov is None:
            blocked.append(
                {
                    "experiment_name": exp_name,
                    "relative_path": str(prov_rel),
                    "verification_status": "corrupted_provenance",
                    "detail": str(prov_err),
                }
            )
            continue

        if (
            entry.get("status") != "completed"
            or prov.get("status") != "completed"
            or prov.get("run_id") != run_id
            or prov.get("experiment_name") != exp_name
        ):
            blocked.append(
                {
                    "experiment_name": exp_name,
                    "relative_path": str(prov_rel),
                    "verification_status": "invalid_run_ref",
                    "detail": "Manifest and provenance run_id/experiment_name/status mismatch.",
                }
            )
            continue

        origin = prov.get("provenance_origin")
        entry_arts = entry.get("artifacts")
        prov_arts = prov.get("artifacts")
        if not isinstance(entry_arts, list) or not isinstance(prov_arts, list) or not entry_arts:
            blocked.append(
                {
                    "experiment_name": exp_name,
                    "relative_path": str(prov_rel),
                    "verification_status": "invalid_artifact_list",
                    "detail": "Missing or empty artifacts list.",
                }
            )
            continue

        # Verify full 5-field artifact mapping consistency between manifest and provenance
        entry_tuples = [_artifact_tuple(a) for a in entry_arts if isinstance(a, dict)]
        prov_tuples = [_artifact_tuple(a) for a in prov_arts if isinstance(a, dict)]
        if (
            len(entry_tuples) != len(entry_arts)
            or len(prov_tuples) != len(prov_arts)
            or sorted(entry_tuples, key=lambda t: str(t[1])) != sorted(prov_tuples, key=lambda t: str(t[1]))
        ):
            blocked.append(
                {
                    "experiment_name": exp_name,
                    "relative_path": str(prov_rel),
                    "verification_status": "inconsistent_mapping",
                    "detail": "suite_manifest.json artifacts do not match per-run provenance.json.",
                }
            )
            continue

        prov_raw = prov_path.read_bytes()
        prov_dirty = detect_line_endings(prov_raw) not in {"LF", "NONE"}
        prov_arts_by_rel = {a["relative_path"]: a for a in prov["artifacts"]}
        new_entry_arts: list[dict[str, Any]] = []
        exp_migrated_items: list[dict[str, Any]] = []
        seen_rels: set[str] = set()

        for art in entry_arts:
            total_active_artifacts += 1
            role = art.get("role")
            rel = art.get("relative_path")
            run_rel = art.get("run_relative_path")
            old_size = art.get("size_bytes")
            old_sha = art.get("sha256")

            if (
                not _is_nonempty_str(role)
                or not _is_nonempty_str(rel)
                or not _is_valid_size_bytes(old_size)
                or not _is_valid_sha256(old_sha)
            ):
                blocked.append(
                    {
                        "experiment_name": exp_name,
                        "relative_path": str(rel or "<missing>"),
                        "verification_status": "invalid_metadata",
                        "detail": "Artifact entry missing valid role, relative_path, size_bytes, or sha256.",
                    }
                )
                continue

            rel_str = str(rel)
            if rel_str in seen_rels:
                blocked.append(
                    {
                        "experiment_name": exp_name,
                        "relative_path": rel_str,
                        "verification_status": "duplicate_artifact",
                        "detail": f"Duplicate artifact relative_path: {rel_str}",
                    }
                )
                continue
            seen_rels.add(rel_str)

            art_path = output_dir / rel_str
            if not art_path.exists():
                blocked.append(
                    {
                        "experiment_name": exp_name,
                        "relative_path": rel_str,
                        "verification_status": "missing",
                        "detail": f"Top-level artifact missing: {rel_str}",
                    }
                )
                continue

            raw = art_path.read_bytes()
            if not _is_pure_eol_equivalent(raw, str(old_sha), int(old_size)):
                blocked.append(
                    {
                        "experiment_name": exp_name,
                        "relative_path": rel_str,
                        "verification_status": "content_mismatch",
                        "detail": "Top-level artifact bytes differ beyond CRLF/LF conversion.",
                    }
                )
                continue

            lf_bytes = normalize_crlf_bytes_to_lf(raw)
            lf_size = len(lf_bytes)
            lf_sha = sha256_bytes(lf_bytes)

            if raw != lf_bytes:
                write_plan.append((art_path, rel_str, lf_bytes))

            # Check per-run copy requirement & exact non-EOL content identity
            needs_run_copy = (origin == "native") and (not rel_str.startswith("runs/"))
            if needs_run_copy and not _is_nonempty_str(run_rel):
                blocked.append(
                    {
                        "experiment_name": exp_name,
                        "relative_path": rel_str,
                        "verification_status": "missing_run_copy_reference",
                        "detail": "Native artifact missing run_relative_path.",
                    }
                )
                continue

            if _is_nonempty_str(run_rel) and not rel_str.startswith("runs/"):
                rc_rel = f"runs/{run_id}/{run_rel}"
                rc_path = output_dir / rc_rel
                if not rc_path.exists():
                    blocked.append(
                        {
                            "experiment_name": exp_name,
                            "relative_path": rc_rel,
                            "verification_status": "missing_run_copy",
                            "detail": f"Per-run artifact copy missing: {rc_rel}",
                        }
                    )
                    continue
                rc_raw = rc_path.read_bytes()
                rc_lf = normalize_crlf_bytes_to_lf(rc_raw)
                if rc_lf != lf_bytes:
                    blocked.append(
                        {
                            "experiment_name": exp_name,
                            "relative_path": rc_rel,
                            "verification_status": "run_copy_content_mismatch",
                            "detail": f"Per-run copy content differs from top-level artifact: {rc_rel}",
                        }
                    )
                    continue
                if rc_raw != lf_bytes:
                    write_plan.append((rc_path, rc_rel, lf_bytes))

            updated_art = dict(art)
            if int(old_size) != lf_size or str(old_sha) != lf_sha:
                updated_art["size_bytes"] = lf_size
                updated_art["sha256"] = lf_sha
                manifest_dirty = True
                prov_dirty = True
                rec_entry = {
                    "experiment": exp_name,
                    "run_id": run_id,
                    "relative_path": rel_str,
                    "pre_migration_size_bytes": int(old_size),
                    "pre_migration_sha256": str(old_sha),
                    "canonical_lf_size_bytes": lf_size,
                    "canonical_lf_sha256": lf_sha,
                }
                exp_migrated_items.append(rec_entry)
                migrated_records.append(rec_entry)

            new_entry_arts.append(updated_art)
            prov_arts_by_rel[rel_str]["size_bytes"] = lf_size
            prov_arts_by_rel[rel_str]["sha256"] = lf_sha

        entry["artifacts"] = new_entry_arts
        if prov_dirty:
            if exp_migrated_items:
                prov["canonical_lf_migration"] = {
                    "migrated_utc": migration_ts,
                    "reason": "Normalized historical Windows CRLF bytes to canonical LF without modifying data content.",
                    "artifacts": exp_migrated_items,
                }
            write_plan.append(
                (prov_path, str(prov_rel), serialize_json_canonical(prov).encode("utf-8"))
            )

    # ABORT BEFORE ANY DISK WRITE if ANY preflight check failed!
    if blocked:
        return {
            "status": "aborted_preflight_failed",
            "migrated_count": 0,
            "unchanged_count": max(0, total_active_artifacts - len(blocked)),
            "blocked_artifacts": blocked,
            "files_modified": [],
        }

    # Check whether suite_manifest.json or manifest.json need writing
    sm_raw = manifest_path.read_bytes()
    leg_path = output_dir / LEGACY_MANIFEST_FILENAME
    leg_needs_lf = leg_path.exists() and detect_line_endings(leg_path.read_bytes()) not in {"LF", "NONE"}
    if manifest_dirty or detect_line_endings(sm_raw) not in {"LF", "NONE"} or leg_needs_lf:
        new_manifest["schema_version"] = PROVENANCE_SCHEMA_VERSION
        new_manifest["updated_utc"] = migration_ts
        if migrated_records:
            new_manifest["canonical_lf_migration"] = {
                "migrated_utc": migration_ts,
                "reason": "Normalized historical Windows CRLF artifact bytes to canonical UTF-8 LF for cross-platform SHA-256 verification.",
                "migrated_artifact_count": len(migrated_records),
                "artifacts": migrated_records,
            }
        write_plan.append(
            (
                manifest_path,
                SUITE_MANIFEST_FILENAME,
                serialize_json_canonical(new_manifest).encode("utf-8"),
            )
        )
        write_plan.append(
            (
                leg_path,
                LEGACY_MANIFEST_FILENAME,
                serialize_json_canonical(_build_legacy_manifest_dict(new_manifest)).encode("utf-8"),
            )
        )

    if not write_plan:
        return {
            "status": "already_canonical_noop",
            "migrated_count": 0,
            "unchanged_count": total_active_artifacts,
            "blocked_artifacts": [],
            "files_modified": [],
        }

    # =========================================================================
    # PHASE 2: CONTROLLED COMMIT WITH SNAPSHOT-BASED BEST-EFFORT ROLLBACK
    # =========================================================================
    snapshots: list[tuple[Path, bytes | None]] = [
        (abs_p, abs_p.read_bytes() if abs_p.exists() else None)
        for abs_p, _, _ in write_plan
    ]
    committed: list[tuple[Path, bytes | None]] = []
    files_modified: list[str] = []

    try:
        for (abs_p, rel_label, data), (_, orig_bytes) in zip(write_plan, snapshots, strict=True):
            write_bytes_canonical(abs_p, data, atomic=True)
            committed.append((abs_p, orig_bytes))
            files_modified.append(rel_label)
    except Exception:
        # Best-effort restoration of any files written before the failure
        for abs_p, orig_bytes in reversed(committed):
            try:
                if orig_bytes is None:
                    abs_p.unlink(missing_ok=True)
                else:
                    write_bytes_canonical(abs_p, orig_bytes, atomic=True)
            except Exception:
                logger.exception("Rollback failed while restoring %s", abs_p)
        # Clean up any stray sibling temp files
        for abs_p, _, _ in write_plan:
            tmp_p = abs_p.with_name(f".{abs_p.name}.tmp")
            with contextlib.suppress(OSError):
                tmp_p.unlink(missing_ok=True)
        raise

    return {
        "status": "migrated",
        "migrated_count": len(migrated_records),
        "unchanged_count": total_active_artifacts - len(migrated_records),
        "blocked_artifacts": [],
        "files_modified": sorted(set(files_modified)),
    }


def validate_suite_manifest(output_dir: Path) -> ProvenanceValidationReport:
    """Strictly read-only structural and cryptographic audit of suite_manifest.json and artifacts."""
    manifest_path = output_dir / SUITE_MANIFEST_FILENAME
    issues: list[IntegrityIssue] = []
    errors: list[str] = []
    warnings: list[str] = []

    def _record_issue(issue: IntegrityIssue) -> None:
        issues.append(issue)
        errors.append(issue.detail)

    if not manifest_path.exists():
        _record_issue(
            IntegrityIssue(
                experiment="<suite>",
                artifact_path=SUITE_MANIFEST_FILENAME,
                issue_type="missing_manifest",
                expected=f"Valid {SUITE_MANIFEST_FILENAME} in {output_dir}",
                actual="File missing",
                recovery_action=(
                    "Run experiments via vision-bench or migrate legacy results via "
                    "`vision-bench provenance --input <dir> --migrate-legacy`."
                ),
                detail=f"Missing required suite manifest: {SUITE_MANIFEST_FILENAME}",
            )
        )
        return ProvenanceValidationReport(
            is_valid=False,
            has_suite_manifest=False,
            warnings=[
                "suite_manifest.json not found; cannot verify artifact integrity."
            ],
            errors=errors,
            integrity_issues=issues,
        )

    manifest, manifest_err = _safe_load_json_dict(manifest_path)
    if manifest is None:
        _record_issue(
            IntegrityIssue(
                experiment="<suite>",
                artifact_path=SUITE_MANIFEST_FILENAME,
                issue_type="corrupted_manifest",
                expected="Valid JSON object conforming to provenance schema 2.0",
                actual=str(manifest_err),
                recovery_action=f"Restore {SUITE_MANIFEST_FILENAME} from git or re-run the suite.",
                detail=f"Corrupted {SUITE_MANIFEST_FILENAME}: {manifest_err}",
            )
        )
        return ProvenanceValidationReport(
            is_valid=False,
            has_suite_manifest=True,
            errors=errors,
            integrity_issues=issues,
        )

    schema_ver = manifest.get("schema_version")
    if schema_ver not in SUPPORTED_SCHEMA_VERSIONS:
        _record_issue(
            IntegrityIssue(
                experiment="<suite>",
                artifact_path=SUITE_MANIFEST_FILENAME,
                issue_type="invalid_schema",
                expected=f"schema_version in {sorted(SUPPORTED_SCHEMA_VERSIONS)}",
                actual=f"schema_version={schema_ver!r}",
                recovery_action="Use a compatible vision-bench version or regenerate the manifest.",
                detail=f"Unsupported or missing schema_version in {SUITE_MANIFEST_FILENAME}: {schema_ver!r}",
            )
        )

    experiments = manifest.get("experiments")
    if not isinstance(experiments, dict) or len(experiments) == 0:
        _record_issue(
            IntegrityIssue(
                experiment="<suite>",
                artifact_path=SUITE_MANIFEST_FILENAME,
                issue_type="empty_experiments",
                expected="Non-empty 'experiments' object with at least one active completed experiment",
                actual=f"experiments={type(experiments).__name__}(len={len(experiments) if isinstance(experiments, dict) else 'N/A'})",
                recovery_action="Run at least one experiment before validating or generating formal reports.",
                detail=f"{SUITE_MANIFEST_FILENAME} has no active registered experiments.",
            )
        )
        return ProvenanceValidationReport(
            is_valid=False,
            has_suite_manifest=True,
            errors=errors,
            integrity_issues=issues,
        )

    summaries: dict[str, dict[str, Any]] = {}
    devices_seen: set[str] = set()
    commits_seen: set[str] = set()
    pytorch_seen: set[str] = set()
    registered_top_files: set[str] = set()
    artifacts_checked = 0
    artifacts_verified = 0

    # Check run history for interrupted ("running") or failed runs (informational warning)
    run_history = manifest.get("run_history", [])
    if isinstance(run_history, list):
        for hist in run_history:
            if not isinstance(hist, dict):
                continue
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
        if not isinstance(entry, dict):
            _record_issue(
                IntegrityIssue(
                    experiment=str(exp_name),
                    artifact_path=SUITE_MANIFEST_FILENAME,
                    issue_type="invalid_run_ref",
                    expected="Experiment manifest entry JSON object",
                    actual=f"{type(entry).__name__}",
                    recovery_action=f"Repair {SUITE_MANIFEST_FILENAME} or re-run {exp_name}.",
                    detail=f"Malformed manifest entry for {exp_name}.",
                )
            )
            continue

        active_run_id = entry.get("run_id")
        if not _is_nonempty_str(active_run_id):
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=SUITE_MANIFEST_FILENAME,
                    issue_type="invalid_run_ref",
                    expected="Non-empty string run_id",
                    actual=f"run_id={active_run_id!r}",
                    recovery_action=f"Restore suite_manifest.json or re-run {exp_name}.",
                    detail=f"Missing or invalid active run_id for {exp_name}: {active_run_id!r}.",
                )
            )

        manifest_status = entry.get("status")
        if manifest_status != "completed":
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=SUITE_MANIFEST_FILENAME,
                    issue_type="invalid_run_ref",
                    expected="Manifest active experiment status='completed'",
                    actual=f"status={manifest_status!r}",
                    recovery_action=f"Re-run {exp_name} cleanly or restore a completed active entry.",
                    detail=f"Active manifest entry for {exp_name} ({active_run_id}) has non-completed status={manifest_status!r}.",
                )
            )

        prov_rel = entry.get("provenance_path")
        prov_path = output_dir / str(prov_rel) if _is_nonempty_str(prov_rel) else None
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

        prov, prov_err = _safe_load_json_dict(prov_path)
        if prov is None:
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=str(prov_rel),
                    issue_type="corrupted_provenance",
                    expected="Valid JSON object in provenance.json",
                    actual=str(prov_err),
                    recovery_action=f"Restore {prov_rel} from git or re-run {exp_name}.",
                    detail=f"Corrupted provenance record for {exp_name} ({prov_rel}): {prov_err}",
                )
            )
            continue

        if prov.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=str(prov_rel),
                    issue_type="invalid_schema",
                    expected=f"schema_version in {sorted(SUPPORTED_SCHEMA_VERSIONS)}",
                    actual=f"schema_version={prov.get('schema_version')!r}",
                    recovery_action=f"Regenerate provenance for {exp_name}.",
                    detail=f"Unsupported schema_version in {prov_rel}: {prov.get('schema_version')!r}",
                )
            )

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
                    expected="Provenance status='completed'",
                    actual=f"status={prov.get('status')!r}",
                    recovery_action=f"Re-run {exp_name} cleanly so only a completed run is active.",
                    detail=f"Active run for {exp_name} ({active_run_id}) has non-completed provenance status={prov.get('status')!r}.",
                )
            )

        origin = prov.get("provenance_origin")
        manifest_origin = entry.get("provenance_origin")
        if origin not in VALID_PROVENANCE_ORIGINS or (
            manifest_origin is not None and manifest_origin != origin
        ):
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=str(prov_rel),
                    issue_type="invalid_run_ref",
                    expected=f"Matching provenance_origin in {sorted(VALID_PROVENANCE_ORIGINS)}",
                    actual=f"manifest={manifest_origin!r}, provenance={origin!r}",
                    recovery_action=f"Repair provenance_origin for {exp_name} or re-run it.",
                    detail=f"Invalid or inconsistent provenance_origin for {exp_name}.",
                )
            )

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

        sw_sum = prov.get("software_summary")
        if isinstance(sw_sum, dict):
            pt_ver = sw_sum.get("pytorch_version")
            if pt_ver and pt_ver != "legacy_unknown":
                pytorch_seen.add(str(pt_ver))

        # Strict artifact list & full 5-field mapping comparison
        entry_arts = entry.get("artifacts")
        prov_arts = prov.get("artifacts")
        if not isinstance(entry_arts, list) or not isinstance(prov_arts, list) or len(entry_arts) == 0:
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=str(prov_rel),
                    issue_type="inconsistent_mapping",
                    expected="Non-empty list of artifact records in both suite_manifest and provenance.json",
                    actual=f"manifest={type(entry_arts).__name__}, provenance={type(prov_arts).__name__}",
                    recovery_action=f"Restore artifacts list for {exp_name} or re-run it.",
                    detail=f"Missing or invalid artifacts list for {exp_name}.",
                )
            )
            continue

        # Check duplicate relative_paths in manifest and provenance
        def _check_dups(
            arts_list: list[Any], src_label: str, experiment_key: str
        ) -> list[tuple[Any, Any, Any, Any, Any]]:
            seen_paths: set[str] = set()
            tuples: list[tuple[Any, Any, Any, Any, Any]] = []
            for a in arts_list:
                if not isinstance(a, dict):
                    _record_issue(
                        IntegrityIssue(
                            experiment=experiment_key,
                            artifact_path=src_label,
                            issue_type="invalid_artifact_metadata",
                            expected="Artifact JSON object",
                            actual=f"{type(a).__name__}",
                            recovery_action=f"Repair {src_label} or re-run {experiment_key}.",
                            detail=f"Malformed artifact record in {src_label} for {experiment_key}.",
                        )
                    )
                    continue
                rp = a.get("relative_path")
                if _is_nonempty_str(rp):
                    if rp in seen_paths:
                        _record_issue(
                            IntegrityIssue(
                                experiment=experiment_key,
                                artifact_path=str(rp),
                                issue_type="duplicate_artifact",
                                expected="Unique relative_path per artifact entry",
                                actual=f"Duplicate relative_path {rp!r} in {src_label}",
                                recovery_action=f"Remove duplicate entry in {src_label} or re-run {experiment_key}.",
                                detail=f"Duplicate artifact path for {experiment_key} in {src_label}: {rp}",
                            )
                        )
                    seen_paths.add(str(rp))
                tuples.append(_artifact_tuple(a))
            return tuples

        entry_tuples = _check_dups(entry_arts, SUITE_MANIFEST_FILENAME, exp_name)
        prov_tuples = _check_dups(prov_arts, str(prov_rel), exp_name)

        if sorted(entry_tuples, key=lambda t: str(t[1])) != sorted(prov_tuples, key=lambda t: str(t[1])):
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=str(prov_rel),
                    issue_type="inconsistent_mapping",
                    expected=(
                        f"Identical (role, relative_path, run_relative_path, size_bytes, sha256) "
                        f"entries in {SUITE_MANIFEST_FILENAME} and {prov_rel}"
                    ),
                    actual=(
                        f"Manifest ({len(entry_tuples)} entries) differs from "
                        f"provenance.json ({len(prov_tuples)} entries)"
                    ),
                    recovery_action=(
                        f"Synchronize {SUITE_MANIFEST_FILENAME} and {prov_rel} from a clean checkout or re-run {exp_name}."
                    ),
                    detail=(
                        f"Inconsistent artifact mapping for {exp_name}: {SUITE_MANIFEST_FILENAME} does not "
                        f"match {prov_rel} across (role, relative_path, run_relative_path, size_bytes, sha256)."
                    ),
                )
            )

        # Verify primary_artifact exists in artifacts AND has role == "raw_json"
        primary_art = entry.get("primary_artifact")
        arts_by_rel = {
            str(a["relative_path"]): a
            for a in entry_arts
            if isinstance(a, dict) and _is_nonempty_str(a.get("relative_path"))
        }
        primary_rec = arts_by_rel.get(str(primary_art)) if _is_nonempty_str(primary_art) else None
        if primary_rec is None or primary_rec.get("role") != "raw_json":
            _record_issue(
                IntegrityIssue(
                    experiment=exp_name,
                    artifact_path=str(primary_art or "<none>"),
                    issue_type="inconsistent_mapping",
                    expected="primary_artifact referencing a registered artifact with role='raw_json'",
                    actual=(
                        f"primary_artifact={primary_art!r}, "
                        f"role={primary_rec.get('role') if primary_rec else 'unregistered'!r}"
                    ),
                    recovery_action=f"Point primary_artifact for {exp_name} to its registered raw_json file.",
                    detail=(
                        f"Invalid primary_artifact mapping for {exp_name}: {primary_art!r} "
                        f"(must reference a registered 'raw_json' artifact)."
                    ),
                )
            )

        # Verify every declared artifact's metadata, on-disk existence, exact size_bytes, exact sha256, and run copy
        missing_arts: list[str] = []
        drifted_arts: list[str] = []
        for art in entry_arts:
            if not isinstance(art, dict):
                continue
            artifacts_checked += 1
            role = art.get("role")
            rel = art.get("relative_path")
            run_rel = art.get("run_relative_path")
            expected_size = art.get("size_bytes")
            expected_sha = art.get("sha256")
            art_ok = True

            if not _is_nonempty_str(role):
                art_ok = False
                _record_issue(
                    IntegrityIssue(
                        experiment=exp_name,
                        artifact_path=str(rel or "<missing>"),
                        issue_type="invalid_artifact_metadata",
                        expected="Non-empty string 'role'",
                        actual=f"role={role!r}",
                        recovery_action=f"Restore artifact role metadata for {exp_name}.",
                        detail=f"Missing or invalid artifact role for {exp_name} ({rel}).",
                    )
                )

            if not _is_nonempty_str(rel):
                art_ok = False
                _record_issue(
                    IntegrityIssue(
                        experiment=exp_name,
                        artifact_path="<missing>",
                        issue_type="invalid_artifact_metadata",
                        expected="Non-empty string 'relative_path'",
                        actual=f"relative_path={rel!r}",
                        recovery_action=f"Restore artifact relative_path metadata for {exp_name}.",
                        detail=f"Missing or invalid artifact relative_path for {exp_name}.",
                    )
                )
                continue

            rel_str = str(rel)
            if "/" not in rel_str:
                registered_top_files.add(rel_str)

            if not _is_valid_size_bytes(expected_size):
                art_ok = False
                drifted_arts.append(rel_str)
                _record_issue(
                    IntegrityIssue(
                        experiment=exp_name,
                        artifact_path=rel_str,
                        issue_type="invalid_artifact_metadata",
                        expected="Non-negative integer 'size_bytes'",
                        actual=f"size_bytes={expected_size!r}",
                        recovery_action=f"Restore recorded size_bytes for {rel_str} or re-run {exp_name}.",
                        detail=f"Missing or invalid size_bytes for {exp_name} ({rel_str}): {expected_size!r}.",
                    )
                )

            if not _is_valid_sha256(expected_sha):
                art_ok = False
                if rel_str not in drifted_arts:
                    drifted_arts.append(rel_str)
                _record_issue(
                    IntegrityIssue(
                        experiment=exp_name,
                        artifact_path=rel_str,
                        issue_type="invalid_artifact_metadata",
                        expected="64-character hexadecimal 'sha256' digest",
                        actual=f"sha256={expected_sha!r}",
                        recovery_action=f"Restore recorded sha256 for {rel_str} or re-run {exp_name}.",
                        detail=f"Missing or invalid sha256 format for {exp_name} ({rel_str}): {expected_sha!r}.",
                    )
                )

            art_path = output_dir / rel_str
            if not art_path.exists():
                art_ok = False
                missing_arts.append(rel_str)
                _record_issue(
                    IntegrityIssue(
                        experiment=exp_name,
                        artifact_path=rel_str,
                        issue_type="missing_artifact",
                        expected=f"size={expected_size} bytes, sha256={str(expected_sha)[:12]}...",
                        actual="File missing",
                        recovery_action=f"Restore {rel_str} from git/archive or re-run {exp_name}.",
                        detail=f"Missing artifact for {exp_name}: {rel_str}",
                    )
                )
                continue

            actual_bytes = art_path.read_bytes()
            actual_size = len(actual_bytes)
            actual_sha = sha256_bytes(actual_bytes)

            if _is_valid_size_bytes(expected_size) and actual_size != int(expected_size):
                art_ok = False
                if rel_str not in drifted_arts:
                    drifted_arts.append(rel_str)
                eol_hint = ""
                if _is_valid_sha256(expected_sha) and _is_pure_eol_equivalent(
                    actual_bytes, str(expected_sha), int(expected_size)
                ):
                    eol_hint = (
                        " (Bytes differ only by CRLF/LF line endings; re-checkout with repo .gitattributes "
                        "or run canonical LF migration.)"
                    )
                _record_issue(
                    IntegrityIssue(
                        experiment=exp_name,
                        artifact_path=rel_str,
                        issue_type="size_mismatch",
                        expected=f"{expected_size} bytes",
                        actual=f"{actual_size} bytes (eol={detect_line_endings(actual_bytes)})",
                        recovery_action=f"Restore unmodified {rel_str} from git or re-run {exp_name}.{eol_hint}",
                        detail=(
                            f"Artifact size mismatch for {exp_name} ({rel_str}): "
                            f"expected {expected_size} bytes, got {actual_size} bytes.{eol_hint}"
                        ),
                    )
                )

            if _is_valid_sha256(expected_sha) and actual_sha != str(expected_sha).lower():
                art_ok = False
                if rel_str not in drifted_arts:
                    drifted_arts.append(rel_str)
                eol_hint = ""
                if _is_pure_eol_equivalent(
                    actual_bytes,
                    str(expected_sha).lower(),
                    int(expected_size) if _is_valid_size_bytes(expected_size) else None,
                ):
                    eol_hint = (
                        " (Bytes differ only by CRLF/LF line endings; check git eol settings / .gitattributes.)"
                    )
                _record_issue(
                    IntegrityIssue(
                        experiment=exp_name,
                        artifact_path=rel_str,
                        issue_type="checksum_mismatch",
                        expected=f"sha256={expected_sha}",
                        actual=f"sha256={actual_sha}",
                        recovery_action=(
                            f"Inspect git diff for {rel_str}, restore the committed file, or re-run {exp_name}.{eol_hint}"
                        ),
                        detail=(
                            f"Stale/modified artifact checksum mismatch for {exp_name} ({rel_str}): "
                            f"expected {str(expected_sha)[:12]}, got {actual_sha[:12]}.{eol_hint}"
                        ),
                    )
                )

            # Enforce per-run copy policy: mandatory for native non-runs/ outputs, optional for migrated_legacy
            requires_run_copy = (origin == "native") and (not rel_str.startswith("runs/"))
            if requires_run_copy and not _is_nonempty_str(run_rel):
                art_ok = False
                drifted_arts.append(rel_str)
                _record_issue(
                    IntegrityIssue(
                        experiment=exp_name,
                        artifact_path=rel_str,
                        issue_type="inconsistent_mapping",
                        expected="Non-empty run_relative_path for native top-level artifact",
                        actual=f"run_relative_path={run_rel!r}",
                        recovery_action=f"Restore run_relative_path and runs/{active_run_id}/ copy for {exp_name}.",
                        detail=f"Native experiment {exp_name} artifact {rel_str} is missing required run_relative_path.",
                    )
                )
            elif _is_nonempty_str(run_rel) and not rel_str.startswith("runs/"):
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
                            expected=f"Per-run copy matching {rel_str} (sha256={str(expected_sha)[:12]}...)",
                            actual="Per-run copy missing",
                            recovery_action=f"Restore {run_copy_rel} from git or re-run {exp_name}.",
                            detail=f"Missing per-run artifact copy for {exp_name}: {run_copy_rel}",
                        )
                    )
                else:
                    rc_bytes = run_copy_path.read_bytes()
                    rc_size = len(rc_bytes)
                    rc_sha = sha256_bytes(rc_bytes)
                    if (
                        (_is_valid_size_bytes(expected_size) and rc_size != int(expected_size))
                        or (_is_valid_sha256(expected_sha) and rc_sha != str(expected_sha).lower())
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

    # Detect unregistered top-level exp_*.json files sitting in output_dir (warn & never auto-trust)
    unregistered: list[str] = []
    for cand in sorted(output_dir.glob("exp_*.json")):
        if cand.name not in registered_top_files:
            unregistered.append(cand.name)
            warnings.append(
                f"Unregistered experiment artifact found in {output_dir.name} and excluded from verified suite: {cand.name}"
            )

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
        unregistered_artifacts=unregistered,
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
        help="Safely migrate verified CRLF artifacts to canonical LF bytes (two-phase, idempotent).",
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
                    f"  BLOCKED: {b['experiment_name']} ({b['relative_path']}): {b['verification_status']}",
                    file=sys.stderr,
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
        print(f"  ERROR: {e}", file=sys.stderr)
    return 0 if audit.is_valid else 2


if __name__ == "__main__":
    sys.exit(_stdlib_cli())
