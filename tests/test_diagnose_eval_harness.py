"""Tests for Phase 5: Evidence-Grounded Agentic Performance Diagnostics (`vision-bench diagnose`).

Pure Python stdlib tests (no PyTorch required) covering:
- Full 20-case deterministic & adversarial evaluation harness (100% unverified rejection,
  0% hallucination escape, 100% root-cause classification across all 4 committed suites
  + synthetic regimes + cross-repo DrosoNav schema).
- CLI `vision-bench diagnose` happy path, multi-suite execution, JSON/Markdown export,
  and non-zero exit code on tampered suites.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from vision_bench.cli import main as cli_main
from vision_bench.diagnose.eval_harness import run_diagnostic_eval_harness

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_20_case_diagnostic_eval_harness_achieves_zero_hallucination_and_full_rejection() -> None:
    scorecard = run_diagnostic_eval_harness(REPO_ROOT)
    failures = [c for c in scorecard["cases"] if not c["passed"]]
    assert not failures, f"Eval harness failures: {failures}"
    assert scorecard["total_cases"] == 20
    assert scorecard["passed_cases"] == 20
    assert scorecard["pass_rate_pct"] == 100.0
    assert scorecard["unverified_rejection_rate_pct"] == 100.0
    assert scorecard["hallucination_escape_rate_pct"] == 0.0


def test_cli_diagnose_multi_suite_outputs_verified_json_and_markdown(tmp_path: Path) -> None:
    json_out = tmp_path / "diag.json"
    md_out = tmp_path / "diag.md"
    rc = cli_main(
        [
            "diagnose",
            "--input",
            str(REPO_ROOT / "results" / "full_gpu"),
            str(REPO_ROOT / "results" / "baseline_stability"),
            str(REPO_ROOT / "results" / "baseline_stability_g6"),
            str(REPO_ROOT / "results" / "linux_docker_validation"),
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
        ]
    )
    assert rc == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["status"] == "VERIFIED"
    assert payload["all_suites_verified"] is True
    assert payload["post_generation_verification"]["passed"] is True
    assert payload["num_findings"] >= 6
    assert len(payload["fact_registry"]) >= 15

    md_text = md_out.read_text(encoding="utf-8")
    assert "# Evidence-Grounded Performance Diagnostic Report" in md_text
    assert "UNVERIFIED" not in md_text
    assert "[F001]" in md_text


def test_cli_diagnose_rejects_tampered_suite_with_nonzero_exit(tmp_path: Path) -> None:
    tampered = tmp_path / "linux_docker_validation"
    shutil.copytree(REPO_ROOT / "results" / "linux_docker_validation", tampered)
    target = tampered / "exp_h_linux_compile.json"
    target.write_bytes(target.read_text(encoding="utf-8").replace("5.0577", "9.9999").encode("utf-8"))

    rc = cli_main(["diagnose", "--input", str(tampered)])
    assert rc == 2

    # Explicit --allow-unverified must stamp UNVERIFIED clearly in output markdown
    md_out = tmp_path / "unverified.md"
    rc_diag = cli_main(["diagnose", "--input", str(tampered), "--allow-unverified", "--markdown-out", str(md_out)])
    assert rc_diag == 0
    assert "UNVERIFIED DIAGNOSTIC OUTPUT" in md_out.read_text(encoding="utf-8")
