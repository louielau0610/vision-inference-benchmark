"""Evidence-grounded agentic performance diagnostics (`vision-bench diagnose`).

Three-layer zero-hallucination diagnostic pipeline (pure Python stdlib):
1. Cryptographic Provenance Sandbox (``sandbox.py``) — rejects tampered or unverified suites.
2. Deterministic Systems Bottleneck Classifier (``classifier.py``) — extracts cited facts & findings.
3. Synthesizer + Post-Generation Numeric & Citation Verifier (``synthesizer.py``, ``verifier.py``).
"""

from vision_bench.diagnose.classifier import (
    BottleneckCategory,
    DiagnosticFinding,
    classify_verified_suite,
)
from vision_bench.diagnose.sandbox import (
    FactRecord,
    FactRegistry,
    ProvenanceRejectionError,
    VerifiedSuiteBundle,
    load_verified_suite_sandbox,
)
from vision_bench.diagnose.synthesizer import (
    CallableLLMSynthesizer,
    DeterministicEvidenceSynthesizer,
    DiagnosisResult,
    diagnose_suites,
)
from vision_bench.diagnose.verifier import (
    NarrativeVerificationResult,
    VerificationViolation,
    verify_diagnostic_narrative,
)

__all__ = [
    "BottleneckCategory",
    "CallableLLMSynthesizer",
    "DeterministicEvidenceSynthesizer",
    "DiagnosisResult",
    "DiagnosticFinding",
    "FactRecord",
    "FactRegistry",
    "NarrativeVerificationResult",
    "ProvenanceRejectionError",
    "VerificationViolation",
    "VerifiedSuiteBundle",
    "classify_verified_suite",
    "diagnose_suites",
    "load_verified_suite_sandbox",
    "verify_diagnostic_narrative",
]
