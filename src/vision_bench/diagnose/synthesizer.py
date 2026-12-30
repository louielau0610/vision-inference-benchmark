"""Layer 3B: Evidence-grounded narrative synthesis & end-to-end ``diagnose_suites()`` pipeline.

Supports two synthesizers sharing an identical Post-Generation Verification gate:
- ``DeterministicEvidenceSynthesizer`` (default, 100% offline, zero external APIs, reproducible).
- ``CallableLLMSynthesizer`` (optional pluggable LLM callable, ALWAYS guarded by
  ``verify_diagnostic_narrative()`` so fabricated numbers or citations are blocked).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from vision_bench.diagnose.classifier import DiagnosticFinding, classify_verified_suite
from vision_bench.diagnose.sandbox import (
    FactRegistry,
    VerifiedSuiteBundle,
    load_verified_suite_sandbox,
)
from vision_bench.diagnose.verifier import (
    NarrativeVerificationResult,
    verify_diagnostic_narrative,
)


class NarrativeHallucinationError(RuntimeError):
    """Raised when generated diagnostic prose fails post-generation numeric/citation verification."""

    def __init__(self, verification: NarrativeVerificationResult) -> None:
        self.verification = verification
        first = verification.violations[0] if verification.violations else None
        detail = (
            f"line {first.line_number} [{first.violation_type}] token={first.observed_token!r}: {first.reason}"
            if first
            else "unknown violation"
        )
        super().__init__(
            f"Post-generation verifier BLOCKED narrative ({len(verification.violations)} violations; first: {detail})"
        )


class DiagnosticSynthesizer(Protocol):
    """Protocol for offline or LLM-backed narrative synthesizers."""

    name: str

    def synthesize(
        self,
        bundles: list[VerifiedSuiteBundle],
        findings: list[DiagnosticFinding],
        registry: FactRegistry,
        *,
        all_verified: bool,
    ) -> str:
        ...


class DeterministicEvidenceSynthesizer:
    """Offline deterministic Markdown synthesizer anchored exclusively to FactRegistry citations."""

    name = "deterministic_offline_v1"

    def synthesize(
        self,
        bundles: list[VerifiedSuiteBundle],
        findings: list[DiagnosticFinding],
        registry: FactRegistry,
        *,
        all_verified: bool,
    ) -> str:
        lines: list[str] = []
        if not all_verified:
            lines.extend(
                [
                    "> **WARNING: UNVERIFIED DIAGNOSTIC OUTPUT — DO NOT PUBLISH.**",
                    "> One or more input suites failed cryptographic provenance validation (`--allow-unverified` active).",
                    "",
                ]
            )
        lines.append("# Evidence-Grounded Performance Diagnostic Report")
        lines.append("")
        lines.append("## 1. Audited Suites & Provenance Status")
        lines.append("")
        lines.append("| Suite | Schema | Verified | Artifacts | Loaded Experiments |")
        lines.append("|---|---|---|---|---|")
        for b in bundles:
            exps = ", ".join(f"`{e}`" for e in sorted(b.artifacts.keys())) or "`none`"
            lines.append(
                f"| `{b.suite_name}` | `{b.suite_schema}` | `{b.verified}` | "
                f"`{b.artifacts_verified}/{b.artifacts_total}` | {exps} |"
            )
        lines.append("")

        lines.append("## 2. Evidence-Anchored Bottleneck & Stability Findings")
        lines.append("")
        if not findings:
            lines.append("No anomalous bottlenecks or regressions triggered across the loaded verified artifacts.")
            lines.append("")
        else:
            for f in findings:
                lines.append(f"### `{f.finding_id}` [{f.severity}] `{f.category.value}` — {f.title}")
                lines.append("")
                lines.append(f"- **Scope**: suite `{f.suite_name}`, experiment `{f.experiment_name}`")
                lines.append(f"- **Evidence**: {f.summary}")
                lines.append(f"- **Action**: {f.recommendation}")
                cites = ", ".join(f"`{c}`" for c in f.citations)
                lines.append(f"- **Cryptographic Citations**: {cites}")
                lines.append("")

        lines.append("## 3. Verified Fact Registry Appendix")
        lines.append("")
        lines.append("| Fact ID | Suite | Artifact (`sha256[:12]`) | JSON Path | Value |")
        lines.append("|---|---|---|---|---|")
        for fact in registry.facts:
            val_s = f"`{fact.value}`" + (f" `{fact.unit}`" if fact.unit else "")
            lines.append(
                f"| `[{fact.fact_id}]` | `{fact.suite_name}` | "
                f"`{fact.artifact_path}@{fact.artifact_sha256[:12]}` | `{fact.json_path}` | {val_s} |"
            )
        lines.append("")
        return "\n".join(lines)


class CallableLLMSynthesizer:
    """Adapter for an optional LLM callable; ALWAYS verified by ``verify_diagnostic_narrative``."""

    def __init__(self, llm_fn: Callable[[str], str], *, name: str = "custom_llm") -> None:
        self._llm_fn = llm_fn
        self.name = name

    def build_prompt(
        self,
        bundles: list[VerifiedSuiteBundle],
        findings: list[DiagnosticFinding],
        registry: FactRegistry,
    ) -> str:
        facts_block = "\n".join(
            f"[{f.fact_id}] {f.metric_name} = {f.value} {f.unit} ({f.citation_ref()})"
            for f in registry.facts
        )
        findings_block = "\n".join(
            f"- {fd.finding_id} ({fd.category.value}, {fd.severity}): {fd.title} | facts={fd.fact_ids}"
            for fd in findings
        )
        return (
            "You are a performance engineer summarizing verified GPU benchmark findings.\n"
            "STRICT RULES:\n"
            "1. Cite exact [Fxxx] fact IDs on every line containing a number.\n"
            "2. Never invent, extrapolate, or modify any number outside the Verified Fact Registry.\n"
            f"Verified Suites: {[b.suite_name for b in bundles]}\n"
            f"Findings:\n{findings_block}\n\n"
            f"Verified Fact Registry:\n{facts_block}\n"
        )

    def synthesize(
        self,
        bundles: list[VerifiedSuiteBundle],
        findings: list[DiagnosticFinding],
        registry: FactRegistry,
        *,
        all_verified: bool,
    ) -> str:
        prompt = self.build_prompt(bundles, findings, registry)
        raw = self._llm_fn(prompt)
        if not all_verified and "UNVERIFIED" not in raw:
            raw = "> **WARNING: UNVERIFIED DIAGNOSTIC OUTPUT — DO NOT PUBLISH.**\n\n" + raw
        return raw


@dataclass
class DiagnosisResult:
    """Complete structured output of ``vision-bench diagnose``."""

    status: str  # "VERIFIED" | "UNVERIFIED_DIAGNOSTIC"
    synthesizer_name: str
    bundles: list[VerifiedSuiteBundle]
    findings: list[DiagnosticFinding]
    registry: FactRegistry
    narrative_markdown: str
    verification: NarrativeVerificationResult
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "synthesizer": self.synthesizer_name,
            "all_suites_verified": all(b.verified for b in self.bundles),
            "suites": [b.to_summary_dict() for b in self.bundles],
            "num_findings": len(self.findings),
            "categories_detected": sorted({f.category.value for f in self.findings}),
            "findings": [f.to_dict() for f in self.findings],
            "fact_registry": self.registry.to_list(),
            "post_generation_verification": self.verification.to_dict(),
            "warnings": list(self.warnings),
        }


def diagnose_suites(
    suite_dirs: list[str | Path],
    *,
    allow_unverified: bool = False,
    synthesizer: DiagnosticSynthesizer | None = None,
    strict_verification: bool = True,
) -> DiagnosisResult:
    """Execute the full 3-layer zero-hallucination diagnostic pipeline across one or more suites."""
    if not suite_dirs:
        raise ValueError("At least one benchmark suite directory must be provided.")

    bundles: list[VerifiedSuiteBundle] = []
    registry = FactRegistry()
    all_findings: list[DiagnosticFinding] = []
    all_warnings: list[str] = []

    for sdir in suite_dirs:
        bundle = load_verified_suite_sandbox(sdir, allow_unverified=allow_unverified)
        bundles.append(bundle)
        all_warnings.extend(bundle.warnings)
        _, suite_findings = classify_verified_suite(bundle, registry=registry)
        # Re-number finding IDs monotonically across multi-suite diagnosis
        for f in suite_findings:
            f.finding_id = f"D{len(all_findings) + 1:03d}"
            all_findings.append(f)

    all_verified = all(b.verified for b in bundles)
    synth = synthesizer if synthesizer is not None else DeterministicEvidenceSynthesizer()
    markdown = synth.synthesize(bundles, all_findings, registry, all_verified=all_verified)
    verification = verify_diagnostic_narrative(markdown, registry, require_line_citations=True)

    if strict_verification and not verification.passed:
        raise NarrativeHallucinationError(verification)

    return DiagnosisResult(
        status="VERIFIED" if all_verified else "UNVERIFIED_DIAGNOSTIC",
        synthesizer_name=synth.name,
        bundles=bundles,
        findings=all_findings,
        registry=registry,
        narrative_markdown=markdown,
        verification=verification,
        warnings=all_warnings,
    )
