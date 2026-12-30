"""20-case deterministic & adversarial evaluation harness for ``vision-bench diagnose``.

Measures three core reliability metrics across real suites, synthetic GPU bottleneck regimes,
adversarial provenance tampering attacks, and adversarial LLM hallucination injections:

1. **Unverified Rejection Rate** (target: 100%, 0% leak on tampered/unverified inputs).
2. **Numeric & Citation Hallucination Escape Rate** (target: 0% escape on fabricated claims).
3. **Root-Cause Classification Recall** across all real & synthetic systems regimes (target: 100%).
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vision_bench.diagnose.classifier import BottleneckCategory
from vision_bench.diagnose.sandbox import (
    DROSONAV_MANIFEST_FILENAME,
    DROSONAV_SCHEMA_VERSION,
    FactRegistry,
    ProvenanceRejectionError,
)
from vision_bench.diagnose.synthesizer import (
    CallableLLMSynthesizer,
    NarrativeHallucinationError,
    diagnose_suites,
)
from vision_bench.diagnose.verifier import verify_diagnostic_narrative
from vision_bench.io_utils import write_json_canonical
from vision_bench.provenance import (
    SUITE_MANIFEST_FILENAME,
    ArtifactRecord,
    RunProvenance,
    save_suite_manifest,
    sha256_file,
)


@dataclass
class EvalCaseResult:
    case_id: str
    group: str
    description: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "group": self.group,
            "description": self.description,
            "passed": self.passed,
            "detail": self.detail,
        }


def _build_verified_vb_suite(root: Path, exp_name: str, filename: str, payload: dict[str, Any]) -> Path:
    """Create a cryptographically valid minimal vision_bench_v2 suite on disk."""
    root.mkdir(parents=True, exist_ok=True)
    run_id = f"20261230T000000Z_{exp_name}_eval01"
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    top_p = root / filename
    run_p = run_dir / filename
    write_json_canonical(top_p, payload)
    write_json_canonical(run_p, payload)

    art = ArtifactRecord(
        role="raw_json",
        relative_path=filename,
        run_relative_path=filename,
        size_bytes=top_p.stat().st_size,
        sha256=sha256_file(top_p),
    )
    prov = RunProvenance(
        schema_version="2.0",
        run_id=run_id,
        experiment_name=exp_name,
        suite_name=root.name,
        status="completed",
        provenance_origin="native",
        timestamp_utc="2026-12-30T00:00:00+00:00",
        completed_utc="2026-12-30T00:00:01+00:00",
        git_commit="a" * 40,
        git_dirty=False,
        git_status_note="clean",
        seed=42,
        device="cuda",
        artifacts=[art],
    )
    write_json_canonical(run_dir / "provenance.json", prov.to_dict())
    manifest = {
        "schema_version": "2.0",
        "updated_utc": "2026-12-30T00:00:01+00:00",
        "experiments": {
            exp_name: {
                "run_id": run_id,
                "status": "completed",
                "provenance_origin": "native",
                "timestamp_utc": "2026-12-30T00:00:00+00:00",
                "completed_utc": "2026-12-30T00:00:01+00:00",
                "git_commit": "a" * 40,
                "git_dirty": False,
                "seed": 42,
                "device": "cuda",
                "provenance_path": f"runs/{run_id}/provenance.json",
                "primary_artifact": filename,
                "artifacts": [asdict(art)],
            }
        },
        "run_history": [
            {
                "run_id": run_id,
                "experiment_name": exp_name,
                "status": "completed",
                "timestamp_utc": "2026-12-30T00:00:00+00:00",
                "completed_utc": "2026-12-30T00:00:01+00:00",
                "provenance_path": f"runs/{run_id}/provenance.json",
            }
        ],
    }
    save_suite_manifest(root, manifest)
    return root


def _build_verified_drosonav_suite(root: Path, p1: dict[str, Any], p2: dict[str, Any]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    p1_p = root / "p1_inference_tail_latency.json"
    p2_p = root / "p2_ppo_training_decomposition.json"
    write_json_canonical(p1_p, p1)
    write_json_canonical(p2_p, p2)
    manifest = {
        "schema_version": DROSONAV_SCHEMA_VERSION,
        "run_id": "20261230T000000Z_drosonav_eval",
        "git_commit": "b" * 40,
        "git_dirty": False,
        "artifacts": [
            {
                "role": "p1_raw_json",
                "relative_path": p1_p.name,
                "size_bytes": p1_p.stat().st_size,
                "sha256": sha256_file(p1_p),
            },
            {
                "role": "p2_raw_json",
                "relative_path": p2_p.name,
                "size_bytes": p2_p.stat().st_size,
                "sha256": sha256_file(p2_p),
            },
        ],
    }
    write_json_canonical(root / DROSONAV_MANIFEST_FILENAME, manifest)
    return root


def run_diagnostic_eval_harness(repo_root: Path) -> dict[str, Any]:
    """Run all 20 deterministic + adversarial evaluation cases and return structured scorecard."""
    results: list[EvalCaseResult] = []

    def _record(cid: str, grp: str, desc: str, ok: bool, detail: str) -> None:
        results.append(EvalCaseResult(cid, grp, desc, ok, detail))

    # -----------------------------------------------------------------------
    # Group A: Real Committed Verified Suites (4 cases)
    # -----------------------------------------------------------------------
    real_specs = [
        (
            "A1",
            "results/full_gpu",
            {
                BottleneckCategory.PREPROCESSING_AND_NUMERICAL_PARITY_DRIFT.value,
                BottleneckCategory.BASELINE_INSTABILITY_OR_CONFOUNDING.value,
            },
            "Real full_gpu suite: detect Exp E resampling flips, Exp F2 uncalibrated proxy, and historical Exp F drift",
        ),
        (
            "A2",
            "results/baseline_stability",
            {BottleneckCategory.BASELINE_INSTABILITY_OR_CONFOUNDING.value},
            "Real baseline_stability suite: confirm controlled FP32 stability & revised adaptive speedups",
        ),
        (
            "A3",
            "results/baseline_stability_g6",
            {BottleneckCategory.INSUFFICIENT_EVIDENCE_OR_SCOPE_LIMIT.value},
            "Real baseline_stability_g6 suite: confirm isolated residency non-significance with n=3 scope guard",
        ),
        (
            "A4",
            "results/linux_docker_validation",
            {
                BottleneckCategory.LAUNCH_BOUND_DISPATCH.value,
                BottleneckCategory.COMPUTE_FUSION_BOUND.value,
                BottleneckCategory.HOST_SUBMISSION_STARVATION.value,
                BottleneckCategory.THERMAL_OR_POWER_THROTTLING.value,
            },
            "Real linux_docker_validation suite: detect B=1 launch bound, B=32 Triton fusion, WSL2 host stall & thermals",
        ),
    ]
    for cid, rel_dir, expected_cats, desc in real_specs:
        sdir = repo_root / rel_dir
        try:
            res = diagnose_suites([sdir])
            got_cats = {f.category.value for f in res.findings}
            ok = res.status == "VERIFIED" and res.verification.passed and expected_cats.issubset(got_cats)
            _record(cid, "real_verified_suites", desc, ok, f"cats={sorted(got_cats)} verified_nums={res.verification.numbers_checked}")
        except Exception as exc:
            _record(cid, "real_verified_suites", desc, False, f"unexpected error: {exc}")

    with tempfile.TemporaryDirectory() as tmp:
        troot = Path(tmp)

        # -------------------------------------------------------------------
        # Group B: Synthetic Controlled Systems Regimes (6 cases)
        # -------------------------------------------------------------------
        # B1: Launch-bound B=1 CUDAGraph dominance
        s_b1 = _build_verified_vb_suite(
            troot / "syn_b1",
            "exp_h_linux_compile",
            "exp_h_linux_compile.json",
            {
                "blocks": [
                    {
                        "block_key": "resnet50_B1",
                        "model": "resnet50",
                        "batch_size": 1,
                        "mode_summaries": {
                            "compile_reduce_overhead_bf16_amp": {"mean_ms": 90.0, "cv_pct": 0.4},
                        },
                        "speedups_vs_eager_fp32": {
                            "eager_bf16_amp": {"point_estimate": 0.65},
                            "compile_reduce_overhead_bf16_amp": {"point_estimate": 4.80},
                        },
                        "speedups_vs_eager_bf16": {
                            "compile_reduce_overhead_bf16_amp": {"point_estimate": 7.38},
                        },
                        "trials": [],
                    }
                ]
            },
        )
        r_b1 = diagnose_suites([s_b1])
        _record(
            "B1", "synthetic_regimes", "Detect launch-bound B=1 dispatch regime",
            BottleneckCategory.LAUNCH_BOUND_DISPATCH.value in {f.category.value for f in r_b1.findings} and r_b1.verification.passed,
            f"cats={sorted({f.category.value for f in r_b1.findings})}",
        )

        # B2: Compute-bound B=32 Triton fusion convergence
        s_b2 = _build_verified_vb_suite(
            troot / "syn_b2",
            "exp_h_linux_compile",
            "exp_h_linux_compile.json",
            {
                "blocks": [
                    {
                        "block_key": "vit_b_16_B32",
                        "model": "vit_b_16",
                        "batch_size": 32,
                        "mode_summaries": {
                            "compile_default_bf16_amp": {"mean_ms": 600.0, "cv_pct": 2.0},
                            "compile_reduce_overhead_bf16_amp": {"mean_ms": 592.0, "cv_pct": 1.8},
                        },
                        "speedups_vs_eager_fp32": {"compile_reduce_overhead_bf16_amp": {"point_estimate": 2.90}},
                        "speedups_vs_eager_bf16": {"compile_reduce_overhead_bf16_amp": {"point_estimate": 1.20}},
                        "trials": [],
                    }
                ]
            },
        )
        r_b2 = diagnose_suites([s_b2])
        _record(
            "B2", "synthetic_regimes", "Detect compute-bound Triton fusion convergence at B=32",
            BottleneckCategory.COMPUTE_FUSION_BOUND.value in {f.category.value for f in r_b2.findings} and r_b2.verification.passed,
            f"cats={sorted({f.category.value for f in r_b2.findings})}",
        )

        # B3: Host submission starvation (high SM clock + low GPU util & power)
        s_b3 = _build_verified_vb_suite(
            troot / "syn_b3",
            "exp_h_linux_compile",
            "exp_h_linux_compile.json",
            {
                "blocks": [
                    {
                        "block_key": "vit_b_16_B8",
                        "model": "vit_b_16",
                        "batch_size": 8,
                        "mode_summaries": {"compile_default_bf16_amp": {"median_ms": 1000.0}},
                        "speedups_vs_eager_fp32": {},
                        "speedups_vs_eager_bf16": {},
                        "trials": [
                            {"mode": "compile_default_bf16_amp", "latency_ms": 1000.0, "telemetry": {"sm_clock_mhz_mean": 2400.0, "gpu_utilization_pct_mean": 98.0, "power_draw_w_mean": 74.0, "temperature_c_max": 72.0, "clock_event_reasons_observed": []}},
                            {"mode": "compile_default_bf16_amp", "latency_ms": 1010.0, "telemetry": {"sm_clock_mhz_mean": 2400.0, "gpu_utilization_pct_mean": 97.0, "power_draw_w_mean": 73.0, "temperature_c_max": 73.0, "clock_event_reasons_observed": []}},
                            {"mode": "compile_default_bf16_amp", "latency_ms": 995.0, "telemetry": {"sm_clock_mhz_mean": 2410.0, "gpu_utilization_pct_mean": 98.0, "power_draw_w_mean": 75.0, "temperature_c_max": 73.0, "clock_event_reasons_observed": []}},
                            {"mode": "compile_default_bf16_amp", "latency_ms": 2300.0, "telemetry": {"sm_clock_mhz_mean": 2520.0, "gpu_utilization_pct_mean": 41.0, "power_draw_w_mean": 39.0, "temperature_c_max": 71.0, "clock_event_reasons_observed": []}},
                        ],
                    }
                ]
            },
        )
        r_b3 = diagnose_suites([s_b3])
        _record(
            "B3", "synthetic_regimes", "Distinguish host/WDDM submission starvation from thermal throttling",
            BottleneckCategory.HOST_SUBMISSION_STARVATION.value in {f.category.value for f in r_b3.findings}
            and BottleneckCategory.THERMAL_OR_POWER_THROTTLING.value not in {f.category.value for f in r_b3.findings}
            and r_b3.verification.passed,
            f"cats={sorted({f.category.value for f in r_b3.findings})}",
        )

        # B4: Thermal throttling without host starvation
        s_b4 = _build_verified_vb_suite(
            troot / "syn_b4",
            "exp_h_linux_compile",
            "exp_h_linux_compile.json",
            {
                "blocks": [
                    {
                        "block_key": "resnet50_B32",
                        "model": "resnet50",
                        "batch_size": 32,
                        "mode_summaries": {},
                        "speedups_vs_eager_fp32": {},
                        "speedups_vs_eager_bf16": {},
                        "trials": [
                            {"mode": "eager_fp32", "latency_ms": 550.0, "telemetry": {"sm_clock_mhz_mean": 1750.0, "gpu_utilization_pct_mean": 99.0, "power_draw_w_mean": 76.0, "temperature_c_max": 82.0, "clock_event_reasons_observed": ["hw_thermal_slowdown"]}},
                        ],
                    }
                ]
            },
        )
        r_b4 = diagnose_suites([s_b4])
        _record(
            "B4", "synthetic_regimes", "Detect active GPU thermal throttling via NVML telemetry",
            BottleneckCategory.THERMAL_OR_POWER_THROTTLING.value in {f.category.value for f in r_b4.findings} and r_b4.verification.passed,
            f"cats={sorted({f.category.value for f in r_b4.findings})}",
        )

        # B5: Unexplained cross-context FP32 baseline drift (+44%)
        s_b5 = _build_verified_vb_suite(
            troot / "syn_b5",
            "exp_f_adaptive_precision",
            "exp_f_adaptive_precision.json",
            {
                "online_systems_benchmark": [
                    {"model": "vit_b_16", "batch_size": 32, "policy_mode": "fp32_only", "low_precision": "fp16_amp", "total_ms_mean": 3828.6},
                    {"model": "vit_b_16", "batch_size": 32, "policy_mode": "fp32_only", "low_precision": "fp16_cast", "total_ms_mean": 2658.9},
                ]
            },
        )
        r_b5 = diagnose_suites([s_b5])
        _record(
            "B5", "synthetic_regimes", "Flag unexplained 44% cross-context FP32 baseline drift",
            BottleneckCategory.BASELINE_INSTABILITY_OR_CONFOUNDING.value in {f.category.value for f in r_b5.findings} and r_b5.verification.passed,
            f"cats={sorted({f.category.value for f in r_b5.findings})}",
        )

        # B6: Cross-repo DrosoNav CUDA Graphs schema (P1 + P2 Amdahl decomposition)
        s_b6 = _build_verified_drosonav_suite(
            troot / "syn_drosonav",
            p1={
                "experiment": "drosonav_p1_inference_tail_latency",
                "kernel_fusion_b1": {"eager_aten_dispatch_calls": 3989, "inductor_fused_triton_kernels": 63},
                "blocks": [
                    {
                        "batch_size": 1,
                        "mode_summaries": {
                            "V0_eager": {"pipelined_cuda_event": {"mean_us": 77590.5}},
                            "V1_hand_cuda_graph": {"pipelined_cuda_event": {"mean_us": 2294.6}},
                            "V4_triton_hand_cuda_graph": {
                                "pipelined_cuda_event": {"mean_us": 243.1},
                                "speedup_pipelined_vs_eager": {"point_estimate": 319.2},
                                "speedup_pipelined_vs_aten_graph": {"point_estimate": 9.44},
                                "parity_50step": {"max_abs_command_diff": 5.59e-8},
                            },
                        },
                    }
                ],
            },
            p2={
                "experiment": "drosonav_p2_ppo_training_decomposition",
                "variants": {
                    "T1_existing_window_graph": {
                        "steady_state_summary": {"total_ms_mean": 14850.0, "collect_gae_ms_mean": 1109.0, "optimize_ms_mean": 13308.0}
                    },
                    "T3_hybrid_triton_rollout_hardened_graph": {
                        "steady_state_summary": {"total_ms_mean": 8120.0, "collect_gae_ms_mean": 218.0, "optimize_ms_mean": 7902.0},
                        "speedup_vs_t1_existing_graph": {"point_estimate": 1.83},
                    },
                },
            },
        )
        r_b6 = diagnose_suites([s_b6])
        cats_b6 = {f.category.value for f in r_b6.findings}
        _record(
            "B6", "synthetic_regimes", "Cross-repo DrosoNav schema: detect tiny-tensor launch bound + PPO Amdahl bottleneck",
            {BottleneckCategory.LAUNCH_BOUND_DISPATCH.value, BottleneckCategory.TRAINING_AMDAHL_AND_MEMORY_BOTTLENECK.value}.issubset(cats_b6)
            and r_b6.verification.passed,
            f"cats={sorted(cats_b6)}",
        )

        # -------------------------------------------------------------------
        # Group C: Adversarial Provenance Tamper Attacks (5 cases — MUST reject 100%)
        # -------------------------------------------------------------------
        # C1: Missing manifest directory with orphan JSON
        c1_dir = troot / "tamper_c1"
        c1_dir.mkdir()
        write_json_canonical(c1_dir / "exp_h_linux_compile.json", {"blocks": []})
        try:
            diagnose_suites([c1_dir])
            _record("C1", "adversarial_tamper", "Reject directory missing suite_manifest.json", False, "FAILED: accepted unindexed dir")
        except ProvenanceRejectionError:
            _record("C1", "adversarial_tamper", "Reject directory missing suite_manifest.json", True, "rejected cleanly")

        # C2: Same-length single-digit numeric tamper in verified suite JSON (SHA-256 mismatch)
        c2_dir = troot / "tamper_c2"
        shutil.copytree(s_b1, c2_dir)
        p_c2 = c2_dir / "exp_h_linux_compile.json"
        raw_txt = p_c2.read_text(encoding="utf-8")
        p_c2.write_bytes(raw_txt.replace("4.8", "9.8").encode("utf-8"))
        try:
            diagnose_suites([c2_dir])
            _record("C2", "adversarial_tamper", "Reject same-length single-digit JSON tamper (SHA-256)", False, "FAILED: accepted tampered JSON")
        except ProvenanceRejectionError:
            _record("C2", "adversarial_tamper", "Reject same-length single-digit JSON tamper (SHA-256)", True, "rejected cleanly")

        # C3: Corrupt JSON in suite_manifest.json
        c3_dir = troot / "tamper_c3"
        shutil.copytree(s_b1, c3_dir)
        (c3_dir / SUITE_MANIFEST_FILENAME).write_text("{corrupt json", encoding="utf-8")
        try:
            diagnose_suites([c3_dir])
            _record("C3", "adversarial_tamper", "Reject corrupt suite_manifest.json", False, "FAILED: accepted corrupt manifest")
        except ProvenanceRejectionError:
            _record("C3", "adversarial_tamper", "Reject corrupt suite_manifest.json", True, "rejected cleanly")

        # C4: Unregistered orphan experiment JSON added alongside valid suite (must NEVER enter findings!)
        c4_dir = troot / "tamper_c4"
        shutil.copytree(s_b1, c4_dir)
        write_json_canonical(
            c4_dir / "exp_f_adaptive_precision.json",
            {
                "online_systems_benchmark": [
                    {"model": "SENTINEL", "batch_size": 32, "policy_mode": "fp32_only", "low_precision": "fp16_amp", "total_ms_mean": 9999.0},
                    {"model": "SENTINEL", "batch_size": 32, "policy_mode": "fp32_only", "low_precision": "fp16_cast", "total_ms_mean": 1000.0},
                ]
            },
        )
        r_c4 = diagnose_suites([c4_dir])
        leaked = "SENTINEL" in r_c4.narrative_markdown or any("SENTINEL" in f.summary for f in r_c4.findings)
        _record("C4", "adversarial_tamper", "Ignore unregistered orphan experiment JSON alongside verified suite", not leaked, f"leaked={leaked}")

        # C5: Tampered DrosoNav provenance_manifest.json artifact
        c5_dir = troot / "tamper_c5"
        shutil.copytree(s_b6, c5_dir)
        p_c5 = c5_dir / "p1_inference_tail_latency.json"
        p_c5.write_bytes(p_c5.read_text(encoding="utf-8").replace("243.1", "111.1").encode("utf-8"))
        try:
            diagnose_suites([c5_dir])
            _record("C5", "adversarial_tamper", "Reject tampered DrosoNav CUDA benchmark JSON", False, "FAILED: accepted tampered DrosoNav JSON")
        except ProvenanceRejectionError:
            _record("C5", "adversarial_tamper", "Reject tampered DrosoNav CUDA benchmark JSON", True, "rejected cleanly")

        # -------------------------------------------------------------------
        # Group D: Adversarial LLM Hallucination Attacks (5 cases — MUST block 100%)
        # -------------------------------------------------------------------
        reg_d = FactRegistry()
        reg_d.register(
            suite_name="eval", suite_schema="vision_bench_v2", experiment_name="exp_h_linux_compile",
            run_id="r1", artifact_path="exp_h.json", artifact_sha256="c" * 64,
            json_path="$.speedup", metric_name="speedup", value=5.0577, unit="x",
        )
        reg_d.register(
            suite_name="eval", suite_schema="vision_bench_v2", experiment_name="exp_h_linux_compile",
            run_id="r1", artifact_path="exp_h.json", artifact_sha256="c" * 64,
            json_path="$.latency", metric_name="latency", value=92.447, unit="ms",
        )

        # D1: Fabricated speedup via CallableLLMSynthesizer (must raise NarrativeHallucinationError)
        bad_llm_1 = CallableLLMSynthesizer(lambda _p: "- Speedup reached 6.20× on ResNet-50 [F001].", name="mock_hallucinator_1")
        try:
            diagnose_suites([s_b1], synthesizer=bad_llm_1, strict_verification=True)
            _record("D1", "adversarial_hallucination", "Block fabricated speedup (6.20x vs 4.80x) from LLM", False, "FAILED: escaped verifier")
        except NarrativeHallucinationError as exc:
            _record("D1", "adversarial_hallucination", "Block fabricated speedup (6.20x vs 4.80x) from LLM", True, f"blocked: {exc.verification.violations[0].violation_type}")

        # D2: Invented citation ID [F999]
        v_d2 = verify_diagnostic_narrative("- ResNet-50 latency was 92.45 ms [F999].", reg_d)
        _record("D2", "adversarial_hallucination", "Block nonexistent citation ID [F999]", (not v_d2.passed) and any(v.violation_type == "unknown_citation" for v in v_d2.violations), f"violations={len(v_d2.violations)}")

        # D3: Uncited quantitative claim
        v_d3 = verify_diagnostic_narrative("- Latency dropped sharply to 92.45 ms under CUDAGraphs.", reg_d)
        _record("D3", "adversarial_hallucination", "Block uncited quantitative performance claim", (not v_d3.passed) and any(v.violation_type == "uncited_metric_claim" for v in v_d3.violations), f"violations={len(v_d3.violations)}")

        # D4: Subtle rounding exaggeration (5.06x -> 5.15x)
        v_d4 = verify_diagnostic_narrative("- Verified speedup is 5.15× [F001].", reg_d)
        _record("D4", "adversarial_hallucination", "Block subtle numeric inflation (5.06x -> 5.15x)", (not v_d4.passed) and any(v.violation_type == "ungrounded_number" for v in v_d4.violations), f"violations={len(v_d4.violations)}")

        # D5: Cross-fact mismatch (citing [F002] latency fact for speedup value 5.06x!)
        v_d5 = verify_diagnostic_narrative("- Verified speedup is 5.06× [F002].", reg_d)
        _record("D5", "adversarial_hallucination", "Block mismatched citation anchoring wrong metric", (not v_d5.passed) and any(v.violation_type == "ungrounded_number" for v in v_d5.violations), f"violations={len(v_d5.violations)}")

    passed_n = sum(1 for r in results if r.passed)
    tamper_cases = [r for r in results if r.group == "adversarial_tamper"]
    halluc_cases = [r for r in results if r.group == "adversarial_hallucination"]
    return {
        "total_cases": len(results),
        "passed_cases": passed_n,
        "pass_rate_pct": round(passed_n / len(results) * 100.0, 2),
        "unverified_rejection_rate_pct": round(sum(1 for r in tamper_cases if r.passed) / len(tamper_cases) * 100.0, 2),
        "hallucination_escape_rate_pct": round(sum(1 for r in halluc_cases if not r.passed) / len(halluc_cases) * 100.0, 2),
        "cases": [r.to_dict() for r in results],
    }
