"""Layer 1: Read-only cryptographic provenance sandbox and immutable FactRegistry.

Supports two verified benchmark suite schemas without touching disk or importing PyTorch:
- ``vision_bench``: validated strictly via ``validate_suite_manifest()`` (``suite_manifest.json``).
- ``drosonav_cuda_bench_v1``: validated strictly via exact SHA-256 & byte-size verification
  against ``provenance_manifest.json``.

Any checksum mismatch, missing manifest, corrupt JSON, or unverified artifact is rejected
before any numeric extraction or diagnosis occurs (unless ``allow_unverified=True`` is
explicitly requested for diagnostic-only inspection, which taints every output).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vision_bench.provenance import (
    SUITE_MANIFEST_FILENAME,
    sha256_file,
    validate_suite_manifest,
)

DROSONAV_MANIFEST_FILENAME = "provenance_manifest.json"
DROSONAV_SCHEMA_VERSION = "drosonav_cuda_bench_v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ProvenanceRejectionError(RuntimeError):
    """Raised when the diagnostic sandbox refuses an unverified or tampered benchmark suite."""

    def __init__(self, suite_dir: Path, reasons: list[str]) -> None:
        self.suite_dir = suite_dir
        self.reasons = list(reasons)
        msg = (
            f"Diagnostic sandbox REJECTED unverified suite '{suite_dir}': "
            + "; ".join(self.reasons[:6])
        )
        super().__init__(msg)


@dataclass(frozen=True)
class FactRecord:
    """Single cryptographically anchored quantitative or categorical fact."""

    fact_id: str
    suite_name: str
    suite_schema: str
    experiment_name: str
    run_id: str
    artifact_path: str
    artifact_sha256: str
    json_path: str
    metric_name: str
    value: float | int | str | bool | None
    unit: str = ""
    context: str = ""

    def citation_ref(self) -> str:
        sha_short = self.artifact_sha256[:12] if self.artifact_sha256 else "unverified"
        return f"{self.artifact_path}@{sha_short}:{self.json_path}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "suite_name": self.suite_name,
            "suite_schema": self.suite_schema,
            "experiment_name": self.experiment_name,
            "run_id": self.run_id,
            "artifact_path": self.artifact_path,
            "artifact_sha256": self.artifact_sha256,
            "json_path": self.json_path,
            "metric_name": self.metric_name,
            "value": self.value,
            "unit": self.unit,
            "context": self.context,
        }


class FactRegistry:
    """Append-only registry of verified numeric facts extracted from sandboxed artifacts."""

    def __init__(self) -> None:
        self._facts: list[FactRecord] = []
        self._by_id: dict[str, FactRecord] = {}

    def register(
        self,
        *,
        suite_name: str,
        suite_schema: str,
        experiment_name: str,
        run_id: str,
        artifact_path: str,
        artifact_sha256: str,
        json_path: str,
        metric_name: str,
        value: float | int | str | bool | None,
        unit: str = "",
        context: str = "",
    ) -> FactRecord:
        fid = f"F{len(self._facts) + 1:03d}"
        rec = FactRecord(
            fact_id=fid,
            suite_name=suite_name,
            suite_schema=suite_schema,
            experiment_name=experiment_name,
            run_id=run_id,
            artifact_path=artifact_path,
            artifact_sha256=artifact_sha256,
            json_path=json_path,
            metric_name=metric_name,
            value=value,
            unit=unit,
            context=context,
        )
        self._facts.append(rec)
        self._by_id[fid] = rec
        return rec

    @property
    def facts(self) -> list[FactRecord]:
        return list(self._facts)

    def get(self, fact_id: str) -> FactRecord | None:
        return self._by_id.get(fact_id)

    def numeric_values(self) -> list[tuple[str, float, str]]:
        """Return (fact_id, float_value, unit) for all finite numeric facts."""
        out: list[tuple[str, float, str]] = []
        for f in self._facts:
            if isinstance(f.value, bool) or f.value is None:
                continue
            if isinstance(f.value, (int, float)) and math.isfinite(float(f.value)):
                out.append((f.fact_id, float(f.value), f.unit))
        return out

    def to_list(self) -> list[dict[str, Any]]:
        return [f.to_dict() for f in self._facts]


@dataclass
class VerifiedArtifactPayload:
    """Verified JSON artifact loaded inside the provenance sandbox."""

    experiment_name: str
    run_id: str
    relative_path: str
    sha256: str
    size_bytes: int
    payload: dict[str, Any]


@dataclass
class VerifiedSuiteBundle:
    """Verified read-only snapshot of a benchmark suite ready for classification."""

    suite_dir: Path
    suite_name: str
    suite_schema: str
    verified: bool
    artifacts_verified: int
    artifacts_total: int
    git_commits: dict[str, str | None] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    artifacts: dict[str, VerifiedArtifactPayload] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "suite_dir": str(self.suite_dir),
            "suite_name": self.suite_name,
            "suite_schema": self.suite_schema,
            "verified": self.verified,
            "artifacts_verified": self.artifacts_verified,
            "artifacts_total": self.artifacts_total,
            "experiments_loaded": sorted(self.artifacts.keys()),
            "git_commits": self.git_commits,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


def _validate_drosonav_manifest(suite_dir: Path) -> tuple[bool, list[str], dict[str, Any], int, int]:
    manifest_path = suite_dir / DROSONAV_MANIFEST_FILENAME
    errors: list[str] = []
    if not manifest_path.is_file():
        return False, [f"Missing {DROSONAV_MANIFEST_FILENAME}"], {}, 0, 0
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Corrupt JSON in {DROSONAV_MANIFEST_FILENAME}: {exc}"], {}, 0, 0
    if not isinstance(manifest, dict):
        return False, [f"{DROSONAV_MANIFEST_FILENAME} root must be a JSON object"], {}, 0, 0
    if manifest.get("schema_version") != DROSONAV_SCHEMA_VERSION:
        errors.append(
            f"Unsupported DrosoNav schema_version={manifest.get('schema_version')!r} "
            f"(expected {DROSONAV_SCHEMA_VERSION!r})"
        )
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("DrosoNav manifest has empty or missing artifacts list")
        return False, errors, manifest, 0, 0

    verified = 0
    seen: set[str] = set()
    for entry in artifacts:
        if not isinstance(entry, dict):
            errors.append("Malformed artifact entry in DrosoNav manifest")
            continue
        rel = entry.get("relative_path")
        sz = entry.get("size_bytes")
        sha = entry.get("sha256")
        if not isinstance(rel, str) or not rel:
            errors.append(f"Missing relative_path in DrosoNav manifest entry: {entry!r}")
            continue
        if rel in seen:
            errors.append(f"Duplicate artifact path in DrosoNav manifest: {rel}")
            continue
        seen.add(rel)
        if not isinstance(sz, int) or isinstance(sz, bool) or sz < 0:
            errors.append(f"Invalid size_bytes for {rel}: {sz!r}")
            continue
        if not isinstance(sha, str) or not _SHA256_RE.match(sha):
            errors.append(f"Invalid sha256 for {rel}: {sha!r}")
            continue
        fp = suite_dir / rel
        if not fp.is_file():
            errors.append(f"Missing registered artifact: {rel}")
            continue
        actual_sz = fp.stat().st_size
        actual_sha = sha256_file(fp)
        if actual_sz != sz:
            errors.append(f"Size mismatch for {rel}: expected {sz}, got {actual_sz}")
            continue
        if actual_sha != sha:
            errors.append(f"SHA-256 mismatch for {rel}: expected {sha[:16]}..., got {actual_sha[:16]}...")
            continue
        verified += 1

    return len(errors) == 0, errors, manifest, verified, len(artifacts)


def load_verified_suite_sandbox(
    suite_dir: str | Path,
    *,
    allow_unverified: bool = False,
) -> VerifiedSuiteBundle:
    """Verify cryptographic provenance and load ONLY manifest-registered primary JSON artifacts."""
    root = Path(suite_dir)
    if not root.exists() or not root.is_dir():
        raise ProvenanceRejectionError(root, [f"Suite directory does not exist: {root}"])

    has_vb = (root / SUITE_MANIFEST_FILENAME).is_file()
    has_dn = (root / DROSONAV_MANIFEST_FILENAME).is_file()

    if not has_vb and not has_dn:
        raise ProvenanceRejectionError(
            root,
            [
                f"No supported provenance manifest found (expected {SUITE_MANIFEST_FILENAME} "
                f"or {DROSONAV_MANIFEST_FILENAME}). Refusing unindexed directory scan."
            ],
        )

    # Schema 1: vision-inference-benchmark suite_manifest.json
    if has_vb:
        audit = validate_suite_manifest(root)
        if not audit.is_valid and not allow_unverified:
            raise ProvenanceRejectionError(root, audit.errors or ["Suite manifest integrity check failed"])

        manifest = json.loads((root / SUITE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        experiments = manifest.get("experiments", {})
        loaded_artifacts: dict[str, VerifiedArtifactPayload] = {}
        git_commits: dict[str, str | None] = {}

        for exp_name, exp_entry in sorted(experiments.items()):
            if not isinstance(exp_entry, dict):
                continue
            if exp_entry.get("status") != "completed" and not allow_unverified:
                continue
            run_id = str(exp_entry.get("run_id") or exp_entry.get("active_run_id") or "")
            primary = exp_entry.get("primary_artifact")
            git_commits[exp_name] = exp_entry.get("git_commit")
            if not isinstance(primary, str) or not primary:
                continue
            art_path = root / primary
            if not art_path.is_file():
                continue
            # Find registered sha256/size_bytes from manifest artifact list
            art_sha = ""
            art_sz = art_path.stat().st_size
            for art in exp_entry.get("artifacts", []):
                if isinstance(art, dict) and art.get("relative_path") == primary:
                    art_sha = str(art.get("sha256") or "")
                    art_sz = int(art.get("size_bytes") or art_sz)
                    break
            try:
                payload = json.loads(art_path.read_text(encoding="utf-8"))
            except Exception as exc:
                if not allow_unverified:
                    raise ProvenanceRejectionError(root, [f"Failed reading verified JSON {primary}: {exc}"]) from exc
                continue
            if isinstance(payload, dict):
                loaded_artifacts[exp_name] = VerifiedArtifactPayload(
                    experiment_name=exp_name,
                    run_id=run_id,
                    relative_path=primary,
                    sha256=art_sha or sha256_file(art_path),
                    size_bytes=art_sz,
                    payload=payload,
                )

        if not loaded_artifacts and not allow_unverified:
            raise ProvenanceRejectionError(root, ["No active completed primary JSON artifacts found in manifest"])

        warnings = list(audit.warnings)
        if not audit.is_valid and allow_unverified:
            warnings.insert(0, "UNVERIFIED DIAGNOSTIC MODE: provenance validation failed; outputs must not be published.")

        return VerifiedSuiteBundle(
            suite_dir=root,
            suite_name=root.name,
            suite_schema="vision_bench_v2",
            verified=audit.is_valid,
            artifacts_verified=audit.artifacts_verified,
            artifacts_total=audit.artifacts_checked,
            git_commits=git_commits,
            warnings=warnings,
            errors=list(audit.errors),
            artifacts=loaded_artifacts,
        )

    # Schema 2: DrosoNav provenance_manifest.json
    ok, errs, manifest, verified_n, total_n = _validate_drosonav_manifest(root)
    if not ok and not allow_unverified:
        raise ProvenanceRejectionError(root, errs)

    run_id = str(manifest.get("run_id") or "unknown")
    git_sha = manifest.get("git_commit")
    loaded_artifacts = {}
    git_commits = {}
    for entry in manifest.get("artifacts", []):
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("role") or "")
        rel = str(entry.get("relative_path") or "")
        if role not in {"p1_raw_json", "p2_raw_json"} or not rel:
            continue
        fp = root / rel
        if not fp.is_file():
            continue
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            if not allow_unverified:
                raise ProvenanceRejectionError(root, [f"Failed reading {rel}: {exc}"]) from exc
            continue
        exp_key = str(payload.get("experiment") or role)
        git_commits[exp_key] = git_sha
        loaded_artifacts[exp_key] = VerifiedArtifactPayload(
            experiment_name=exp_key,
            run_id=run_id,
            relative_path=rel,
            sha256=str(entry.get("sha256") or sha256_file(fp)),
            size_bytes=int(entry.get("size_bytes") or fp.stat().st_size),
            payload=payload,
        )

    warnings: list[str] = []
    if manifest.get("git_dirty") is True:
        warnings.append(f"DrosoNav benchmark run {run_id} executed on a dirty git working tree.")
    if not ok and allow_unverified:
        warnings.insert(0, "UNVERIFIED DIAGNOSTIC MODE: DrosoNav provenance validation failed.")

    return VerifiedSuiteBundle(
        suite_dir=root,
        suite_name=root.name,
        suite_schema=DROSONAV_SCHEMA_VERSION,
        verified=ok,
        artifacts_verified=verified_n,
        artifacts_total=total_n,
        git_commits=git_commits,
        warnings=warnings,
        errors=errs,
        artifacts=loaded_artifacts,
    )
