"""Layer 3A: Automated Post-Generation Numeric & Citation Verifier.

Parses every numeric token and every ``[Fxxx]`` citation in a generated diagnostic narrative
(whether produced by the deterministic synthesizer or an external LLM) and enforces:

1. **Citation Validity**: Every ``[Fxxx]`` citation must exist in the verified ``FactRegistry``.
2. **Evidence Binding**: Every analytical line/bullet containing quantitative performance values
   must cite at least one valid ``[Fxxx]`` fact ID.
3. **Zero Numeric Hallucination**: Every quantitative number appearing in a cited statement
   must match a grounded numeric value in the cited ``FactRegistry`` (within decimal-rounding
   tolerance and explicit unit-conversion equivalents such as ``ms <-> s`` or ``ratio <-> %``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from vision_bench.diagnose.sandbox import FactRecord, FactRegistry

_CITATION_RE = re.compile(r"\[(F\d{3,})\]")
# Match numeric tokens (optionally signed, scientific notation, commas, suffixes like x / × / %)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_@/\\-])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)(%|×|x|ms|µs|us|s|MiB|MB|W|MHz|°C|Hz)?"
)
# Structural patterns that are labels/identifiers rather than benchmark measurements:
# e.g. "B=32", "FP32", "BF16", "2x2", "Top-1", "95% CI", "10 Hz", "ResNet-50", "ViT-B/16", "P99", "G6", "F2", "SHA-256", "2026-12-30"
_STRUCTURAL_STRIP_PATTERNS = [
    re.compile(r"\[F\d{3,}\]"),  # citation tags themselves
    re.compile(r"`[^`]+`"),  # inline code identifiers (run_id, sha256, json_path, file names)
    re.compile(r"\b(?:FP32|FP16|BF16|INT8|TF32|SM\s*\d+\.\d+|CUDA\s*\d+\.\d+|PyTorch\s*\d+\.\d+(?:\.\d+)?|Triton\s*\d+\.\d+(?:\.\d+)?)\b"),
    re.compile(r"\b(?:ResNet-50|ViT-B/16|MobileNetV3-Large|ImageNet-1K|Imagenette2-320|COCO\s*2017|WSL2|RTX\s*4060|P50|P95|P99\.9|P99|T0|T1|T2|T3|V0|V1|V2|V3|V4|G0|G1|G2|G3|G4|G5|G6|R0|R1|R2|R3|F2|P1|P2)\b"),
    re.compile(r"\b(?:Top-1|Top-5|2×2|2x2|95%\s*CI|95%\s*confidence|10\s*Hz|SHA-256|0-D|3-layer|50-step|32-step|5-round|200-round)\b", re.IGNORECASE),
    re.compile(r"\bB\s*=\s*\d+\b"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}[^\s]*)?\b"),
    re.compile(r"\b[0-9a-f]{12,64}\b"),
    re.compile(r"^\s*#{1,6}\s+.*$"),  # markdown headings
    re.compile(r"^\s*\d+\.\s+"),  # ordered list numbers
]


@dataclass(frozen=True)
class VerificationViolation:
    """Single grounding violation detected in a diagnostic narrative."""

    line_number: int
    violation_type: str  # "unknown_citation" | "uncited_metric_claim" | "ungrounded_number"
    observed_token: str
    line_excerpt: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_number": self.line_number,
            "violation_type": self.violation_type,
            "observed_token": self.observed_token,
            "line_excerpt": self.line_excerpt,
            "reason": self.reason,
        }


@dataclass
class NarrativeVerificationResult:
    """Result of automated Post-Generation Numeric & Citation Verification."""

    passed: bool
    citations_checked: int
    numbers_checked: int
    violations: list[VerificationViolation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "citations_checked": self.citations_checked,
            "numbers_checked": self.numbers_checked,
            "num_violations": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
        }


def _decimal_places(num_str: str) -> int:
    s = num_str.replace(",", "").lstrip("+-")
    if "e" in s.lower():
        mantissa, exp_s = s.lower().split("e", 1)
        exp = int(exp_s)
        m_dec = len(mantissa.split(".")[1]) if "." in mantissa else 0
        return max(0, m_dec - exp)
    if "." in s:
        return len(s.split(".")[1])
    return 0


def _candidate_equivalents(val: float, unit: str) -> list[float]:
    """Generate exact unit-conversion equivalents of a grounded fact value."""
    cands = [val, abs(val)]
    u = unit.lower()
    if u in {"ratio", "fraction"}:
        cands.extend([val * 100.0, abs(val) * 100.0])
    elif u in {"%", "pct"}:
        cands.extend([val / 100.0, abs(val) / 100.0])
    elif u == "ms":
        cands.extend([val / 1000.0, val * 1000.0])  # ms <-> s and ms <-> us
    elif u in {"us", "µs"}:
        cands.extend([val / 1000.0, val / 1e6])
    elif u == "s":
        cands.extend([val * 1000.0, val / 60.0])
    return cands


def _matches_any_fact(
    observed_val: float,
    observed_raw: str,
    facts: list[FactRecord],
) -> bool:
    dec = _decimal_places(observed_raw)
    # Allow rounding tolerance strictly bounded by displayed decimal precision
    # e.g. "5.06" (2 decimals) allows ±0.0055; integer "505" allows ±0.55 if source was float, or exact match
    abs_tol = (0.55 * (10.0 ** (-dec))) if dec > 0 else 0.55
    rel_tol = 1e-4

    for f in facts:
        if isinstance(f.value, bool) or f.value is None:
            continue
        if not isinstance(f.value, (int, float)):
            continue
        fval = float(f.value)
        if not math.isfinite(fval):
            continue
        for eq in _candidate_equivalents(fval, f.unit):
            diff = abs(observed_val - eq)
            if diff <= max(abs_tol, rel_tol * max(1.0, abs(eq))):
                return True
    return False


def _strip_structural_tokens(line: str) -> str:
    cleaned = line
    for pat in _STRUCTURAL_STRIP_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    return cleaned


def verify_diagnostic_narrative(
    narrative_text: str,
    registry: FactRegistry,
    *,
    require_line_citations: bool = True,
) -> NarrativeVerificationResult:
    """Strictly verify all citations and numeric tokens in ``narrative_text`` against ``registry``."""
    violations: list[VerificationViolation] = []
    citations_checked = 0
    numbers_checked = 0
    all_facts = registry.facts

    for lineno, raw_line in enumerate(narrative_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("---") or stripped.startswith("|---"):
            continue
        # Skip table header lines and provenance banner lines
        if stripped.startswith("|") and all(c in "|-: " for c in stripped):
            continue

        # 1. Validate every [Fxxx] citation on this line
        cited_ids = _CITATION_RE.findall(raw_line)
        line_facts: list[FactRecord] = []
        for cid in cited_ids:
            citations_checked += 1
            rec = registry.get(cid)
            if rec is None:
                violations.append(
                    VerificationViolation(
                        line_number=lineno,
                        violation_type="unknown_citation",
                        observed_token=f"[{cid}]",
                        line_excerpt=stripped[:160],
                        reason=f"Citation [{cid}] does not exist in the verified FactRegistry.",
                    )
                )
            else:
                line_facts.append(rec)

        # 2. Extract non-structural numeric tokens
        cleaned = _strip_structural_tokens(raw_line)
        matches = list(_NUMBER_RE.finditer(cleaned))
        if not matches:
            continue

        if require_line_citations and not cited_ids:
            # Flag uncited quantitative claims (ignore pure integer counts <= 9 only if no unit suffix)
            for m in matches:
                raw_num, suffix = m.group(1), m.group(2) or ""
                if not suffix and "." not in raw_num and "e" not in raw_num.lower() and abs(int(raw_num.replace(",", ""))) <= 9:
                    continue
                numbers_checked += 1
                violations.append(
                    VerificationViolation(
                        line_number=lineno,
                        violation_type="uncited_metric_claim",
                        observed_token=f"{raw_num}{suffix}",
                        line_excerpt=stripped[:160],
                        reason="Quantitative claim has no [Fxxx] citation anchoring it to a verified artifact.",
                    )
                )
            continue

        # 3. Verify every numeric token matches the cited facts on this line (strictly scoped!)
        pool = line_facts if line_facts else all_facts
        for m in matches:
            raw_num, suffix = m.group(1), m.group(2) or ""
            try:
                val = float(raw_num.replace(",", ""))
            except ValueError:
                continue
            # Ignore trivial small structural counts without decimals/units (e.g. "2 modes", "3 blocks")
            if not suffix and "." not in raw_num and "e" not in raw_num.lower() and abs(val) <= 9:
                continue
            numbers_checked += 1
            if not _matches_any_fact(val, raw_num, pool):
                violations.append(
                    VerificationViolation(
                        line_number=lineno,
                        violation_type="ungrounded_number",
                        observed_token=f"{raw_num}{suffix}",
                        line_excerpt=stripped[:160],
                        reason=(
                            f"Numeric value {raw_num}{suffix} is not grounded in cited facts "
                            f"{[f.fact_id for f in pool]}."
                        ),
                    )
                )

    return NarrativeVerificationResult(
        passed=len(violations) == 0,
        citations_checked=citations_checked,
        numbers_checked=numbers_checked,
        violations=violations,
    )
