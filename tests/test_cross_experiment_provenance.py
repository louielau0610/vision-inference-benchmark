"""Regression tests closing cross-experiment historical provenance gaps in Experiment G reports."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from vision_bench.cli import main as cli_main
from vision_bench.provenance import ProvenanceIntegrityError
from vision_bench.visualization.plots import generate_all_reports_and_figures

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_FULL_GPU = REPO_ROOT / "results" / "full_gpu"
REAL_BASELINE_STABILITY = REPO_ROOT / "results" / "baseline_stability"


def _write_sentinel_exp_f(target_json: Path) -> None:
    target_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "exp_f_adaptive_precision",
        "online_systems_benchmark": [
            {
                "model": "vit_b_16",
                "batch_size": 32,
                "policy_name": "fp32_only",
                "low_precision": "SENTINEL",
                "raw_trial_total_ms": [7776.0, 7778.0],
            }
        ],
    }
    target_json.write_text(json.dumps(payload), encoding="utf-8", newline="\n")


def test_formal_report_ignores_forged_cwd_historical_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Planting an unregistered SENTINEL Exp F JSON in CWD must NEVER enter formal Figure 16."""
    exp_g_copy = tmp_path / "exp_g_suite"
    shutil.copytree(REAL_BASELINE_STABILITY, exp_g_copy)

    # Plant forged historical JSON in CWD under results/full_gpu/exp_f_adaptive_precision.json
    cwd_fake = tmp_path / "work"
    _write_sentinel_exp_f(cwd_fake / "results" / "full_gpu" / "exp_f_adaptive_precision.json")
    monkeypatch.chdir(cwd_fake)

    figs_dir = tmp_path / "figs_standalone"
    report_path, figs = generate_all_reports_and_figures(exp_g_copy, figures_dir=figs_dir)
    assert report_path.name == "report.md"

    svg_text = (figs_dir / "fig16_fp32_baseline_contexts.svg").read_text(encoding="utf-8")
    assert "SENTINEL" not in svg_text
    assert "7777" not in svg_text
    assert "Historical Exp F" not in svg_text

    rep_text = report_path.read_text(encoding="utf-8")
    assert "External Historical Reference Provenance" in rep_text
    assert "`not_provided`" in rep_text


def test_formal_report_accepts_verified_explicit_historical_exp_f(tmp_path: Path) -> None:
    """Explicitly passing the verified full_gpu directory overlays verified Exp F and records SHA-256."""
    exp_g_copy = tmp_path / "exp_g_suite"
    shutil.copytree(REAL_BASELINE_STABILITY, exp_g_copy)
    figs_dir = tmp_path / "figs_verified_hist"

    report_path, _ = generate_all_reports_and_figures(
        exp_g_copy,
        figures_dir=figs_dir,
        historical_results_dir=REAL_FULL_GPU,
    )
    svg_text = (figs_dir / "fig16_fp32_baseline_contexts.svg").read_text(encoding="utf-8")
    assert "Historical Exp F" in svg_text
    assert "3829" in svg_text  # Real verified fp16_amp mean (3828.6 ms)

    rep_text = report_path.read_text(encoding="utf-8")
    assert "External Historical Reference Provenance" in rep_text
    assert "`verified`" in rep_text
    assert "20261229T154007Z_fadaptivep_38d55e" in rep_text
    assert "SHA-256" in rep_text


def test_formal_report_rejects_missing_historical_manifest_and_tampered_checksum_and_orphan(
    tmp_path: Path,
) -> None:
    """Explicit historical dir without manifest, with bad SHA-256, or with orphan run file MUST fail."""
    exp_g_copy = tmp_path / "exp_g_suite"
    shutil.copytree(REAL_BASELINE_STABILITY, exp_g_copy)

    # 1. Missing suite_manifest.json (contains unregistered SENTINEL JSON)
    hist_no_manifest = tmp_path / "hist_no_manifest"
    _write_sentinel_exp_f(hist_no_manifest / "exp_f_adaptive_precision.json")
    with pytest.raises(ProvenanceIntegrityError):
        generate_all_reports_and_figures(
            exp_g_copy,
            figures_dir=tmp_path / "figs_fail_1",
            historical_results_dir=hist_no_manifest,
        )
    assert not (tmp_path / "figs_fail_1" / "fig16_fp32_baseline_contexts.svg").exists()

    # 2. Tampered Experiment F JSON checksum inside otherwise valid full_gpu copy
    hist_tampered = tmp_path / "hist_tampered"
    shutil.copytree(REAL_FULL_GPU, hist_tampered)
    _write_sentinel_exp_f(hist_tampered / "exp_f_adaptive_precision.json")
    with pytest.raises(ProvenanceIntegrityError):
        generate_all_reports_and_figures(
            exp_g_copy,
            figures_dir=tmp_path / "figs_fail_2",
            historical_results_dir=hist_tampered,
        )
    assert not (tmp_path / "figs_fail_2" / "fig16_fp32_baseline_contexts.svg").exists()

    # CLI also returns non-zero exit code without Python traceback
    rc = cli_main(
        [
            "report",
            "--input",
            str(exp_g_copy),
            "--figures-dir",
            str(tmp_path / "figs_cli_fail"),
            "--historical-results-dir",
            str(hist_tampered),
        ]
    )
    assert rc == 2

    # 3. Orphan JSON sitting only inside runs/<old_run>/ with no suite_manifest.json
    hist_orphan = tmp_path / "hist_orphan"
    _write_sentinel_exp_f(hist_orphan / "runs" / "old_run_001" / "exp_f_adaptive_precision.json")
    with pytest.raises(ProvenanceIntegrityError):
        generate_all_reports_and_figures(
            exp_g_copy,
            figures_dir=tmp_path / "figs_fail_3",
            historical_results_dir=hist_orphan,
        )


def test_diagnostic_mode_omits_unverified_historical_sentinel_from_svg(tmp_path: Path) -> None:
    """Even under --allow-unverified, invalid SENTINEL historical data is omitted and never plotted."""
    exp_g_copy = tmp_path / "exp_g_suite"
    shutil.copytree(REAL_BASELINE_STABILITY, exp_g_copy)

    hist_bad = tmp_path / "hist_bad"
    _write_sentinel_exp_f(hist_bad / "exp_f_adaptive_precision.json")

    figs_dir = tmp_path / "figs_diag"
    report_path, _ = generate_all_reports_and_figures(
        exp_g_copy,
        figures_dir=figs_dir,
        allow_unverified=True,
        historical_results_dir=hist_bad,
    )
    svg_text = (figs_dir / "fig16_fp32_baseline_contexts.svg").read_text(encoding="utf-8")
    assert "SENTINEL" not in svg_text
    assert "7777" not in svg_text
    assert "Historical Exp F" not in svg_text

    rep_text = report_path.read_text(encoding="utf-8")
    assert "`omitted_unverified`" in rep_text
    assert "Historical Error (omitted from plots)" in rep_text
