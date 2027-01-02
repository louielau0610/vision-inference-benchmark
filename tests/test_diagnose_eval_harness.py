"""Offline diagnostic regressions for the CLI, manifests, and evidence checks."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from vision_bench.cli import main as cli_main
from vision_bench.diagnose.eval_harness import (
    _build_verified_vb_suite,
    run_diagnostic_eval_harness,
)
from vision_bench.diagnose.sandbox import FactRegistry
from vision_bench.diagnose.verifier import verify_diagnostic_narrative

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_twenty_diagnostic_regression_cases() -> None:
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
    assert "Stability audit FAIL" in md_text
    assert "Cross-session comparability is UNVERIFIABLE" in md_text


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


def test_measurements_preserve_units_sign_and_citation_scope() -> None:
    registry = FactRegistry()
    registry.register(
        suite_name="test", suite_schema="vision_bench_v2", experiment_name="latency",
        run_id="example", artifact_path="sample.json", artifact_sha256="0" * 64,
        json_path="$.latency", metric_name="latency", value=1200, unit="ms",
    )
    assert verify_diagnostic_narrative("Latency 1.2 s [F001]", registry).passed
    for invalid in (
        "# Latency 1200 s [F001]",
        "Latency -1200 ms [F001]",
        "Latency 1200 ms [F999]",
        "Latency 1200 ms\nSource [F001]",
        "Latency `1200.5 s` [F001]",
    ):
        assert not verify_diagnostic_narrative(invalid, registry).passed, invalid


def test_diagnose_keeps_inputs_and_exports_separate(tmp_path: Path) -> None:
    suite = tmp_path / "suite"
    shutil.copytree(REPO_ROOT / "results" / "linux_docker_validation", suite)
    source = suite / "exp_h_linux_compile.json"
    original = source.read_bytes()
    args = ["diagnose", "--input", str(suite)]
    assert cli_main([*args, "--json-out", str(source)]) == 2
    assert source.read_bytes() == original
    output = tmp_path / "report"
    assert cli_main([*args, "--json-out", str(output), "--markdown-out", str(output)]) == 2
    assert not output.exists()


def test_diagnose_rejects_out_of_suite_primary_even_in_preview(tmp_path: Path) -> None:
    suite = tmp_path / "suite"
    shutil.copytree(REPO_ROOT / "results" / "linux_docker_validation", suite)
    path = suite / "suite_manifest.json"
    manifest = json.loads(path.read_bytes())
    experiment = next(iter(manifest["experiments"].values()))
    experiment["primary_artifact"] = "../other.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert cli_main(["diagnose", "--input", str(suite), "--allow-unverified"]) == 2


def test_missing_telemetry_does_not_imply_host_delay(tmp_path: Path) -> None:
    for missing in ("power_draw_w_mean", "sm_clock_mhz_mean"):
        telemetry = {"gpu_utilization_pct_mean": 40, "sm_clock_mhz_mean": 2100, "power_draw_w_mean": 20}
        del telemetry[missing]
        trials = [
            {"mode": "eager_fp32", "latency_ms": 10, "telemetry": {"power_draw_w_mean": 60}}
            for _ in range(3)
        ]
        if missing == "power_draw_w_mean":
            for trial in trials:
                trial["telemetry"] = None
        trials.append({"mode": "eager_fp32", "latency_ms": 25, "telemetry": telemetry})
        suite = _build_verified_vb_suite(
            tmp_path / missing, "exp_h_linux_compile", "exp_h_linux_compile.json",
            {"blocks": [{"model": "test", "batch_size": 8, "trials": trials}]},
        )
        report = tmp_path / "report.json"
        assert cli_main(["diagnose", "--input", str(suite), "--json-out", str(report)]) == 0
        assert json.loads(report.read_bytes())["num_findings"] == 0
