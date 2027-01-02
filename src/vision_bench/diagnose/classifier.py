"""Layer 2: Deterministic systems bottleneck & anomaly classifier.

Inspects verified benchmark payloads (both ``vision_bench_v2`` suites A–H and
``drosonav_cuda_bench_v1`` suites P1–P2), populates the immutable ``FactRegistry``
with exact ``artifact@sha256:json_path`` anchors, and emits structured, evidence-linked
``DiagnosticFinding`` records across seven systems engineering root-cause categories.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from vision_bench.diagnose.sandbox import (
    FactRecord,
    FactRegistry,
    VerifiedArtifactPayload,
    VerifiedSuiteBundle,
)


class BottleneckCategory(str, Enum):
    LAUNCH_BOUND_DISPATCH = "LAUNCH_BOUND_DISPATCH"
    COMPUTE_FUSION_BOUND = "COMPUTE_FUSION_BOUND"
    HOST_SUBMISSION_STARVATION = "HOST_SUBMISSION_STARVATION"
    THERMAL_OR_POWER_THROTTLING = "THERMAL_OR_POWER_THROTTLING"
    PREPROCESSING_AND_NUMERICAL_PARITY_DRIFT = "PREPROCESSING_AND_NUMERICAL_PARITY_DRIFT"
    BASELINE_INSTABILITY_OR_CONFOUNDING = "BASELINE_INSTABILITY_OR_CONFOUNDING"
    TRAINING_AMDAHL_AND_MEMORY_BOTTLENECK = "TRAINING_AMDAHL_AND_MEMORY_BOTTLENECK"
    INSUFFICIENT_EVIDENCE_OR_SCOPE_LIMIT = "INSUFFICIENT_EVIDENCE_OR_SCOPE_LIMIT"


@dataclass
class DiagnosticFinding:
    """Single evidence-anchored systems diagnostic finding."""

    finding_id: str
    category: BottleneckCategory
    severity: str  # "CRITICAL" | "WARNING" | "INFO" | "VERIFIED_OK"
    title: str
    summary: str
    recommendation: str
    suite_name: str
    experiment_name: str
    fact_ids: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "category": self.category.value,
            "severity": self.severity,
            "title": self.title,
            "summary": self.summary,
            "recommendation": self.recommendation,
            "suite_name": self.suite_name,
            "experiment_name": self.experiment_name,
            "fact_ids": list(self.fact_ids),
            "citations": list(self.citations),
        }


def _reg(
    registry: FactRegistry,
    bundle: VerifiedSuiteBundle,
    art: VerifiedArtifactPayload,
    *,
    json_path: str,
    metric_name: str,
    value: float | int | str | bool | None,
    unit: str = "",
    context: str = "",
) -> FactRecord:
    return registry.register(
        suite_name=bundle.suite_name,
        suite_schema=bundle.suite_schema,
        experiment_name=art.experiment_name,
        run_id=art.run_id,
        artifact_path=art.relative_path,
        artifact_sha256=art.sha256,
        json_path=json_path,
        metric_name=metric_name,
        value=value,
        unit=unit,
        context=context,
    )


def _add_finding(
    findings: list[DiagnosticFinding],
    *,
    category: BottleneckCategory,
    severity: str,
    title: str,
    summary: str,
    recommendation: str,
    bundle: VerifiedSuiteBundle,
    art: VerifiedArtifactPayload,
    facts: list[FactRecord],
) -> None:
    fid = f"D{len(findings) + 1:03d}"
    findings.append(
        DiagnosticFinding(
            finding_id=fid,
            category=category,
            severity=severity,
            title=title,
            summary=summary,
            recommendation=recommendation,
            suite_name=bundle.suite_name,
            experiment_name=art.experiment_name,
            fact_ids=[f.fact_id for f in facts],
            citations=[f.citation_ref() for f in facts],
        )
    )


# ---------------------------------------------------------------------------
# Per-Experiment Deterministic Analyzers
# ---------------------------------------------------------------------------

def _diagnose_exp_e(
    bundle: VerifiedSuiteBundle, art: VerifiedArtifactPayload, reg: FactRegistry, findings: list[DiagnosticFinding]
) -> None:
    p = art.payload
    ab = p.get("ab_comparison", [])
    by_var = {row.get("variant"): (idx, row) for idx, row in enumerate(ab) if isinstance(row, dict)}
    if "pil_nchw" in by_var and "gpu_channels_last" in by_var:
        i0, r0 = by_var["pil_nchw"]
        i3, r3 = by_var["gpu_channels_last"]
        f_base = _reg(reg, bundle, art, json_path=f"$.ab_comparison[{i0}].total_ms_mean", metric_name="pil_nchw_total_ms", value=r0["total_ms_mean"], unit="ms")
        f_pre = _reg(reg, bundle, art, json_path=f"$.ab_comparison[{i0}].preprocess_share_pct", metric_name="pil_nchw_preprocess_share_pct", value=r0["preprocess_share_pct"], unit="%")
        f_opt = _reg(reg, bundle, art, json_path=f"$.ab_comparison[{i3}].total_ms_mean", metric_name="gpu_channels_last_total_ms", value=r3["total_ms_mean"], unit="ms")
        f_sp = _reg(reg, bundle, art, json_path=f"$.ab_comparison[{i3}].speedup_vs_baseline", metric_name="gpu_channels_last_speedup", value=r3["speedup_vs_baseline"], unit="x")

        flip_cmp = p.get("flip_set_comparisons", {})
        ab_ac = flip_cmp.get("A_vs_B__against__A_vs_C", {})
        mem_fmt = flip_cmp.get("memory_format_effect_pil_vs_gpu", {})
        facts = [f_base, f_pre, f_opt, f_sp]
        if ab_ac and mem_fmt:
            f_flips = _reg(reg, bundle, art, json_path="$.flip_set_comparisons.A_vs_B__against__A_vs_C.shared_flip_count", metric_name="shared_resampling_flips", value=ab_ac.get("shared_flip_count"), unit="count")
            f_jacc = _reg(reg, bundle, art, json_path="$.flip_set_comparisons.A_vs_B__against__A_vs_C.jaccard_similarity", metric_name="flip_set_jaccard", value=ab_ac.get("jaccard_similarity"), unit="ratio")
            f_mflips = _reg(reg, bundle, art, json_path="$.flip_set_comparisons.memory_format_effect_pil_vs_gpu.second_flip_count", metric_name="channels_last_additional_flips", value=mem_fmt.get("second_flip_count"), unit="count")
            facts.extend([f_flips, f_jacc, f_mflips])
            _add_finding(
                findings,
                category=BottleneckCategory.PREPROCESSING_AND_NUMERICAL_PARITY_DRIFT,
                severity="INFO",
                title="Preprocessing time and prediction changes across resize and layout variants",
                summary=(
                    f"CPU preprocessing accounted for {r0['preprocess_share_pct']:.1f}% [{f_pre.fact_id}] of baseline "
                    f"latency ({r0['total_ms_mean']:.1f} ms [{f_base.fact_id}]); moving crops to GPU + channels_last "
                    f"changed latency to {r3['total_ms_mean']:.1f} ms [{f_opt.fact_id}] ({r3['speedup_vs_baseline']:.2f}× [{f_sp.fact_id}]). "
                    f"The 2×2 comparison recorded {mem_fmt.get('second_flip_count')} additional flips from channels_last [{f_mflips.fact_id}] "
                    f"while PIL-vs-GPU resizing flips {ab_ac.get('shared_flip_count')} identical regions (Jaccard={ab_ac.get('jaccard_similarity'):.2f}) [{f_flips.fact_id}][{f_jacc.fact_id}]."
                ),
                recommendation="Deploy GPU crop preprocessing + channels_last for throughput, and lock resize antialiasing/interpolation backend when strict Top-1 parity with PIL pipelines is required.",
                bundle=bundle,
                art=art,
                facts=facts,
            )


def _diagnose_exp_f(
    bundle: VerifiedSuiteBundle, art: VerifiedArtifactPayload, reg: FactRegistry, findings: list[DiagnosticFinding]
) -> None:
    p = art.payload
    online = p.get("online_systems_benchmark", [])
    # Detect cross-context FP32 baseline drift (the real historical anomaly in Experiment F!)
    by_model_bs: dict[tuple[str, int], list[tuple[int, str, float]]] = {}
    for idx, row in enumerate(online):
        if isinstance(row, dict) and row.get("policy_mode") == "fp32_only":
            key = (str(row.get("model")), int(row.get("batch_size", 0)))
            by_model_bs.setdefault(key, []).append(
                (idx, str(row.get("low_precision")), float(row.get("total_ms_mean", 0.0)))
            )

    for (model_name, bs), entries in sorted(by_model_bs.items()):
        if len(entries) < 2:
            continue
        entries = [e for e in entries if e[2] > 0]
        if len(entries) < 2:
            continue
        min_e = min(entries, key=lambda e: e[2])
        max_e = max(entries, key=lambda e: e[2])
        drift_pct = (max_e[2] - min_e[2]) / min_e[2] * 100.0
        if drift_pct >= 15.0:
            f_hi = _reg(reg, bundle, art, json_path=f"$.online_systems_benchmark[{max_e[0]}].total_ms_mean", metric_name=f"{model_name}_B{bs}_{max_e[1]}_fp32_ms", value=max_e[2], unit="ms")
            f_lo = _reg(reg, bundle, art, json_path=f"$.online_systems_benchmark[{min_e[0]}].total_ms_mean", metric_name=f"{model_name}_B{bs}_{min_e[1]}_fp32_ms", value=min_e[2], unit="ms")
            f_dr = _reg(reg, bundle, art, json_path=f"$.online_systems_benchmark[{max_e[0]}].total_ms_mean#drift_pct_vs_{min_e[0]}", metric_name=f"{model_name}_B{bs}_fp32_drift_pct", value=drift_pct, unit="%")
            _add_finding(
                findings,
                category=BottleneckCategory.BASELINE_INSTABILITY_OR_CONFOUNDING,
                severity="CRITICAL",
                title=f"Cross-context FP32 baseline drift detected on {model_name} (B={bs})",
                summary=(
                    f"Identical strict-FP32 workload diverged by {drift_pct:.1f}% [{f_dr.fact_id}] across precision contexts "
                    f"on {model_name} B={bs}: {max_e[1]} context measured {max_e[2]:.1f} ms [{f_hi.fact_id}] vs. "
                    f"{min_e[1]} context at {min_e[2]:.1f} ms [{f_lo.fact_id}]."
                ),
                recommendation="Do not quote unverified speedup ratios against drifted baselines; run randomized multi-session stability auditing with live NVML telemetry (Experiment G).",
                bundle=bundle,
                art=art,
                facts=[f_hi, f_lo, f_dr],
            )


def _diagnose_exp_f2(
    bundle: VerifiedSuiteBundle, art: VerifiedArtifactPayload, reg: FactRegistry, findings: list[DiagnosticFinding]
) -> None:
    p = art.payload
    vd = p.get("view_disagreement_signal_analysis", {})
    if isinstance(vd, dict) and vd.get("p_value") is not None:
        rho = float(vd.get("spearman_rho", 0.0))
        pval = float(vd.get("p_value", 1.0))
        n_reg = int(vd.get("num_regions", 0))
        if pval >= 0.05:
            f_rho = _reg(reg, bundle, art, json_path="$.view_disagreement_signal_analysis.spearman_rho", metric_name="view_disagreement_spearman_rho", value=rho, unit="")
            f_p = _reg(reg, bundle, art, json_path="$.view_disagreement_signal_analysis.p_value", metric_name="view_disagreement_pvalue", value=pval, unit="")
            f_n = _reg(reg, bundle, art, json_path="$.view_disagreement_signal_analysis.num_regions", metric_name="view_disagreement_num_regions", value=n_reg, unit="count")
            _add_finding(
                findings,
                category=BottleneckCategory.PREPROCESSING_AND_NUMERICAL_PARITY_DRIFT,
                severity="WARNING",
                title="Uncalibrated view-disagreement fallback proxy shows no significant drift correlation",
                summary=(
                    f"Across {n_reg} COCO regions [{f_n.fact_id}], global-vs-local view cosine has Spearman rho={rho:.3f} "
                    f"[{f_rho.fact_id}] (p={pval:.3f} [{f_p.fact_id}]), providing no statistically significant signal "
                    f"for FP16 feature drift."
                ),
                recommendation="Use static FP16 AMP with shared-image patch reuse + batched focal crops instead of deploying unvalidated heuristic fallback triggers.",
                bundle=bundle,
                art=art,
                facts=[f_n, f_rho, f_p],
            )


def _diagnose_exp_g(
    bundle: VerifiedSuiteBundle, art: VerifiedArtifactPayload, reg: FactRegistry, findings: list[DiagnosticFinding]
) -> None:
    p = art.payload
    pa = p.get("primary_analysis", {})
    ra = pa.get("regression_audit", {})
    status = str(ra.get("overall_status") or "UNKNOWN")
    paired = pa.get("paired_comparisons", {})
    rel_diffs: list[tuple[str, float]] = []
    for k, v in paired.items():
        if isinstance(v, dict):
            rd = v.get("pooled_relative_diff_pct")
            if rd is None:
                rd = v.get("relative_diff_pct")
            if rd is not None:
                rel_diffs.append((k, float(rd)))
    if rel_diffs:
        worst_k, worst_v = max(rel_diffs, key=lambda kv: abs(kv[1]))
        field_key = "pooled_relative_diff_pct" if "pooled_relative_diff_pct" in paired[worst_k] else "relative_diff_pct"
        f_worst = _reg(reg, bundle, art, json_path=f"$.primary_analysis.paired_comparisons.{worst_k}.{field_key}", metric_name="worst_fp32_context_rel_diff_pct", value=worst_v, unit="%")
        f_ns = _reg(reg, bundle, art, json_path="$.primary_analysis.num_sessions", metric_name="exp_g_num_sessions", value=pa.get("num_sessions"), unit="count")
        f_nt = _reg(reg, bundle, art, json_path="$.primary_analysis.total_trials", metric_name="exp_g_total_trials", value=pa.get("total_trials"), unit="count")
        sev = "VERIFIED_OK" if bundle.verified and abs(worst_v) < 5.0 and status == "PASS" else "WARNING"
        _add_finding(
            findings,
            category=BottleneckCategory.BASELINE_INSTABILITY_OR_CONFOUNDING,
            severity=sev,
            title=f"Controlled multi-session FP32 baseline audit: {status}",
            summary=(
                f"Across {pa.get('num_sessions')} sessions [{f_ns.fact_id}] ({pa.get('total_trials')} trials [{f_nt.fact_id}]), "
                f"the largest co-resident FP32 context delta was {worst_v:+.2f}% [{f_worst.fact_id}]. "
                "This comparison covers the measured sessions."
            ),
            recommendation="Anchor adaptive precision speedup claims strictly to matched, telemetry-verified baselines rather than sequential single-session runs.",
            bundle=bundle,
            art=art,
            facts=[f_ns, f_nt, f_worst],
        )

    # Check controlled adaptive re-evaluation results
    ar = p.get("adaptive_reevaluation", {})
    for mname in ("vit_b_16", "resnet50"):
        entry = ar.get(mname)
        if not isinstance(entry, dict):
            continue
        if entry.get("comparability_valid") is False or entry.get("pooled_estimates_status") == "suppressed_non_comparable":
            continue
        comparable = (
            entry.get("comparability_valid") is True
            and entry.get("comparability_status") == "PASS"
            and entry.get("pooled_estimates_status") == "valid"
            and bool(entry.get("sessions"))
            and entry.get("expected_num_sessions") == len(entry["sessions"])
            and bool(entry.get("expected_trials_per_session"))
        )
        sp_raw = entry.get("adaptive_speedup_vs_matched_fp32")
        sp_val = sp_raw.get("point_estimate") if isinstance(sp_raw, dict) else sp_raw
        sp_path = (
            f"$.adaptive_reevaluation.{mname}.adaptive_speedup_vs_matched_fp32.point_estimate"
            if isinstance(sp_raw, dict)
            else f"$.adaptive_reevaluation.{mname}.adaptive_speedup_vs_matched_fp32"
        )
        ov = entry.get("adaptive_overhead_vs_static_pct")
        if sp_val is not None:
            f_sp = _reg(reg, bundle, art, json_path=sp_path, metric_name=f"{mname}_controlled_adaptive_speedup", value=float(sp_val), unit="x")
            facts = [f_sp]
            extra = ""
            if ov is not None:
                f_ov = _reg(reg, bundle, art, json_path=f"$.adaptive_reevaluation.{mname}.adaptive_overhead_vs_static_pct", metric_name=f"{mname}_adaptive_overhead_pct", value=ov, unit="%")
                facts.append(f_ov)
                extra = f" ({float(ov):+.2f}% vs. static BF16 [{f_ov.fact_id}])"
            _add_finding(
                findings,
                category=BottleneckCategory.BASELINE_INSTABILITY_OR_CONFOUNDING,
                severity="INFO" if comparable else "WARNING",
                title=f"Adaptive BF16 timing for {mname}",
                summary=(
                    f"The recorded ratio against FP32 was {float(sp_val):.2f}× [{f_sp.fact_id}]{extra}. "
                    + ("The run reports a passed comparability check." if comparable else
                       "Cross-session comparability is UNVERIFIABLE because protocol metadata is incomplete.")
                ),
                recommendation="Check session configuration and paired trials before using this estimate.",
                bundle=bundle,
                art=art,
                facts=facts,
            )


def _diagnose_exp_g6(
    bundle: VerifiedSuiteBundle, art: VerifiedArtifactPayload, reg: FactRegistry, findings: list[DiagnosticFinding]
) -> None:
    p = art.payload
    bpc = p.get("block_paired_comparisons", {})
    par = p.get("parity_summary", {})
    nb = p.get("num_blocks")
    pids = p.get("unique_pid_count")
    if bpc:
        facts: list[FactRecord] = []
        f_nb = _reg(reg, bundle, art, json_path="$.num_blocks", metric_name="g6_num_blocks", value=nb, unit="count")
        f_pids = _reg(reg, bundle, art, json_path="$.unique_pid_count", metric_name="g6_unique_pids", value=pids, unit="count")
        facts.extend([f_nb, f_pids])
        pvals: list[float] = []
        for comp_name, comp in sorted(bpc.items()):
            if isinstance(comp, dict) and comp.get("paired_t_pvalue") is not None:
                pv = float(comp["paired_t_pvalue"])
                pvals.append(pv)
                facts.append(
                    _reg(reg, bundle, art, json_path=f"$.block_paired_comparisons.{comp_name}.paired_t_pvalue", metric_name=f"g6_{comp_name}_pvalue", value=pv, unit="")
                )
        status = p.get("regression_audit", {}).get("overall_status", "UNKNOWN")
        note = f"Stability audit {status}."
        if pvals:
            note += f" Minimum unadjusted paired-test p={min(pvals):.4g} across the recorded contrasts."
        else:
            note += " No paired-test p-values were available."
        diffs = [v["max_abs_logit_diff"] for v in par.values()
                 if isinstance(v, dict) and v.get("max_abs_logit_diff") is not None]
        if diffs:
            f_par = _reg(reg, bundle, art, json_path="$.parity_summary#max_abs_logit_diff",
                         metric_name="g6_max_abs_logit_diff", value=max(diffs), unit="")
            facts.append(f_par)
            note += f" Largest recorded logit difference={max(diffs):.4g} [{f_par.fact_id}]."
        refs = " ".join(f"[{f.fact_id}]" for f in facts[2:] if f.metric_name.endswith("_pvalue"))
        _add_finding(
            findings,
            category=BottleneckCategory.INSUFFICIENT_EVIDENCE_OR_SCOPE_LIMIT,
            severity="WARNING" if status != "PASS" else "INFO",
            title="Isolated-process memory residency and latency",
            summary=(
                f"{pids} processes [{f_pids.fact_id}] in {nb} blocks [{f_nb.fact_id}]. {note} {refs}"
            ),
            recommendation="Check block-level intervals and throttling before attributing latency to residency.",
            bundle=bundle,
            art=art,
            facts=facts,
        )


def _diagnose_exp_h(
    bundle: VerifiedSuiteBundle, art: VerifiedArtifactPayload, reg: FactRegistry, findings: list[DiagnosticFinding]
) -> None:
    p = art.payload
    blocks = p.get("blocks", [])
    thermal_blocks: list[str] = []
    max_temp_overall = 0.0
    max_temp_path = ""

    for b_idx, blk in enumerate(blocks):
        if not isinstance(blk, dict):
            continue
        model = str(blk.get("model"))
        bs = int(blk.get("batch_size", 0))
        ms = blk.get("mode_summaries", {})
        sp_fp32 = blk.get("speedups_vs_eager_fp32", {})
        sp_bf16 = blk.get("speedups_vs_eager_bf16", {})

        # 1. Detect launch-bound dispatch regime (B=1 eager BF16 regression + reduce-overhead win)
        e_bf16_sp = sp_fp32.get("eager_bf16_amp", {}).get("point_estimate")
        ro_sp = sp_fp32.get("compile_reduce_overhead_bf16_amp", {}).get("point_estimate")
        ro_vs_bf16 = sp_bf16.get("compile_reduce_overhead_bf16_amp", {}).get("point_estimate")
        ro_cv = ms.get("compile_reduce_overhead_bf16_amp", {}).get("cv_pct")
        def_summary = ms.get("compile_default_bf16_amp", {})
        ro_summary = ms.get("compile_reduce_overhead_bf16_amp", {})
        def_mean_key = "mean" if "mean" in def_summary else "mean_ms"
        ro_mean_key = "mean" if "mean" in ro_summary else "mean_ms"
        def_mean = def_summary.get(def_mean_key)
        ro_mean = ro_summary.get(ro_mean_key)

        if ro_cv is not None and ro_vs_bf16 is not None and bs == 1 and e_bf16_sp is not None and float(e_bf16_sp) < 0.95 and ro_sp is not None and float(ro_sp) >= 1.5:
            f_ebf = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].speedups_vs_eager_fp32.eager_bf16_amp.point_estimate", metric_name=f"{model}_B{bs}_eager_bf16_speedup", value=e_bf16_sp, unit="x")
            f_ro = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].speedups_vs_eager_fp32.compile_reduce_overhead_bf16_amp.point_estimate", metric_name=f"{model}_B{bs}_reduce_overhead_speedup", value=ro_sp, unit="x")
            f_ro_bf = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].speedups_vs_eager_bf16.compile_reduce_overhead_bf16_amp.point_estimate", metric_name=f"{model}_B{bs}_reduce_overhead_vs_bf16", value=ro_vs_bf16, unit="x")
            f_cv = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].mode_summaries.compile_reduce_overhead_bf16_amp.cv_pct", metric_name=f"{model}_B{bs}_reduce_overhead_cv_pct", value=ro_cv, unit="%")
            _add_finding(
                findings,
                category=BottleneckCategory.LAUNCH_BOUND_DISPATCH,
                severity="CRITICAL",
                title=f"Possible dispatch overhead on {model} (B={bs})",
                summary=(
                    f"At B={bs}, eager BF16 AMP regressed to {float(e_bf16_sp):.2f}× vs. FP32 [{f_ebf.fact_id}]. "
                    f"The reduce-overhead mode delivered "
                    f"{float(ro_sp):.2f}× vs. FP32 [{f_ro.fact_id}] ({float(ro_vs_bf16):.2f}× vs. eager BF16 [{f_ro_bf.fact_id}]) "
                    f"with CV={float(ro_cv):.2f}% [{f_cv.fact_id}]."
                ),
                recommendation=f"Profile {model} dispatch and confirm graph capture before attributing the speedup.",
                bundle=bundle,
                art=art,
                facts=[f_ebf, f_ro, f_ro_bf, f_cv],
            )

        # 2. Detect compute-bound Triton fusion convergence (B >= 32)
        if ro_sp is not None and bs >= 32 and def_mean and ro_mean and ro_vs_bf16 and float(ro_vs_bf16) >= 1.10:
            gap_pct = abs(float(def_mean) - float(ro_mean)) / float(ro_mean) * 100.0
            if gap_pct <= 5.0:
                f_dm = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].mode_summaries.compile_default_bf16_amp.{def_mean_key}", metric_name=f"{model}_B{bs}_compile_default_ms", value=def_mean, unit="ms")
                f_rm = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].mode_summaries.compile_reduce_overhead_bf16_amp.{ro_mean_key}", metric_name=f"{model}_B{bs}_reduce_overhead_ms", value=ro_mean, unit="ms")
                f_gap = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].mode_summaries.compile_default_bf16_amp.{def_mean_key}#gap_pct_vs_reduce_overhead", metric_name=f"{model}_B{bs}_compile_gap_pct", value=gap_pct, unit="%")
                f_sp = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].speedups_vs_eager_fp32.compile_reduce_overhead_bf16_amp.point_estimate", metric_name=f"{model}_B{bs}_reduce_overhead_speedup_fp32", value=ro_sp, unit="x")
                f_bf = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].speedups_vs_eager_bf16.compile_reduce_overhead_bf16_amp.point_estimate", metric_name=f"{model}_B{bs}_reduce_overhead_speedup_bf16", value=ro_vs_bf16, unit="x")
                _add_finding(
                    findings,
                    category=BottleneckCategory.COMPUTE_FUSION_BOUND,
                    severity="INFO",
                    title=f"Similar compiled latencies on {model} at B={bs}",
                    summary=(
                        f"At B={bs}, compile_default ({float(def_mean):.1f} ms [{f_dm.fact_id}]) and reduce-overhead "
                        f"({float(ro_mean):.1f} ms [{f_rm.fact_id}]) converge within {gap_pct:.2f}% [{f_gap.fact_id}] with reduce-overhead reaching "
                        f"{float(ro_vs_bf16):.2f}× vs. eager BF16 [{f_bf.fact_id}] ({float(ro_sp):.2f}× vs. FP32 [{f_sp.fact_id}]). "
                        f"The comparison does not isolate fusion."
                    ),
                    recommendation=f"At B={bs}, compile_default delivers nearly all steady-state benefit if dynamic batch shapes preclude CUDAGraph capture.",
                    bundle=bundle,
                    art=art,
                    facts=[f_dm, f_rm, f_gap, f_sp, f_bf],
                )

        # 3. Inspect raw trials for HOST_SUBMISSION_STARVATION vs THERMAL_OR_POWER_THROTTLING
        trials = blk.get("trials", [])
        by_mode_trials: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for t_idx, tr in enumerate(trials):
            if not isinstance(tr, dict):
                continue
            by_mode_trials.setdefault(str(tr.get("mode")), []).append((t_idx, tr))
            te = tr.get("telemetry") or {}
            t_max = te.get("temperature_c_max")
            if t_max is not None and float(t_max) > max_temp_overall:
                max_temp_overall = float(t_max)
                max_temp_path = f"$.blocks[{b_idx}].trials[{t_idx}].telemetry.temperature_c_max"
            reasons = te.get("clock_event_reasons_observed") or []
            if any(r in {"hw_thermal_slowdown", "sw_thermal_slowdown"} for r in reasons) and blk.get("block_key") not in thermal_blocks:
                thermal_blocks.append(str(blk.get("block_key")))

        for mname, m_trials in by_mode_trials.items():
            lats = [float(tr.get("latency_ms", 0.0)) for _, tr in m_trials if tr.get("latency_ms")]
            if len(lats) < 4:
                continue
            med_lat = statistics.median(lats)
            for t_idx, tr in m_trials:
                lat = float(tr.get("latency_ms") or 0.0)
                te = tr.get("telemetry") or {}
                util = te.get("gpu_utilization_pct_mean")
                pwr = te.get("power_draw_w_mean")
                clk = te.get("sm_clock_mhz_mean")
                if pwr is None or clk is None:
                    continue
                if lat >= 1.5 * med_lat and util is not None and float(util) < 65.0:
                    other_pwrs = [
                        float((x.get("telemetry") or {}).get("power_draw_w_mean"))
                        for _, x in m_trials
                        if x is not tr and (x.get("telemetry") or {}).get("power_draw_w_mean") is not None
                    ]
                    med_pwr = statistics.median(other_pwrs) if other_pwrs else None
                    if med_pwr is not None and float(pwr) < 0.78 * med_pwr:
                        f_lat = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].trials[{t_idx}].latency_ms", metric_name=f"{model}_B{bs}_{mname}_spike_ms", value=lat, unit="ms")
                        med_key = "median" if "median" in ms.get(mname, {}) else "median_ms"
                        med_path = f"$.blocks[{b_idx}].mode_summaries.{mname}.{med_key}"
                        if ms.get(mname, {}).get(med_key) != med_lat:
                            med_path = f"$.blocks[{b_idx}].trials#median_latency_ms_for_{mname}"
                        f_med = _reg(reg, bundle, art, json_path=med_path, metric_name=f"{model}_B{bs}_{mname}_median_ms", value=med_lat, unit="ms")
                        f_util = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].trials[{t_idx}].telemetry.gpu_utilization_pct_mean", metric_name=f"{model}_B{bs}_{mname}_spike_util_pct", value=util, unit="%")
                        f_clk = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].trials[{t_idx}].telemetry.sm_clock_mhz_mean", metric_name=f"{model}_B{bs}_{mname}_spike_sm_clock_mhz", value=clk, unit="MHz")
                        f_pwr = _reg(reg, bundle, art, json_path=f"$.blocks[{b_idx}].trials[{t_idx}].telemetry.power_draw_w_mean", metric_name=f"{model}_B{bs}_{mname}_spike_power_w", value=pwr, unit="W")
                        _add_finding(
                            findings,
                            category=BottleneckCategory.HOST_SUBMISSION_STARVATION,
                            severity="WARNING",
                            title=f"Possible host submission delay in {model} B={bs} {mname}",
                            summary=(
                                f"Trial latency spiked to {lat:.1f} ms [{f_lat.fact_id}] vs. median {med_lat:.1f} ms [{f_med.fact_id}] "
                                f"with an SM clock of {float(clk):.0f} MHz [{f_clk.fact_id}]. GPU utilization and power were "
                                f"{float(util):.1f}% [{f_util.fact_id}] / {float(pwr):.1f} W [{f_pwr.fact_id}]. "
                                f"Sampled telemetry alone cannot identify the cause."
                            ),
                            recommendation="Compare host launch and GPU execution traces for the outlier. Retain the trial.",
                            bundle=bundle,
                            art=art,
                            facts=[f_lat, f_med, f_clk, f_util, f_pwr],
                        )
                        break

    if thermal_blocks and max_temp_path:
        f_temp = _reg(reg, bundle, art, json_path=max_temp_path, metric_name="exp_h_peak_gpu_temp_c", value=max_temp_overall, unit="°C")
        _add_finding(
            findings,
            category=BottleneckCategory.THERMAL_OR_POWER_THROTTLING,
            severity="INFO",
            title="Thermal slowdown flags were recorded",
            summary=(
                f"NVML telemetry recorded peak GPU temperature {max_temp_overall:.0f} °C [{f_temp.fact_id}] with "
                f"thermal/power slowdown flags across sustained blocks ({', '.join(thermal_blocks)})."
            ),
            recommendation="Keep balanced randomized-block ordering across modes and check per-mode clock and temperature distributions.",
            bundle=bundle,
            art=art,
            facts=[f_temp],
        )


def _diagnose_drosonav_p1(
    bundle: VerifiedSuiteBundle, art: VerifiedArtifactPayload, reg: FactRegistry, findings: list[DiagnosticFinding]
) -> None:
    p = art.payload
    kf = p.get("kernel_fusion_b1", {})
    blocks = p.get("blocks", [])
    if not blocks:
        return
    b0 = blocks[0]
    bs = int(b0.get("batch_size", 1))
    ms = b0.get("mode_summaries", {})
    v0 = ms.get("V0_eager")
    v1 = ms.get("V1_hand_cuda_graph")
    v4 = ms.get("V4_triton_hand_cuda_graph")
    if v0 and v1 and v4:
        f_aten = _reg(reg, bundle, art, json_path="$.kernel_fusion_b1.eager_aten_dispatch_calls", metric_name="drosonav_eager_aten_calls", value=kf.get("eager_aten_dispatch_calls"), unit="count")
        f_trit = _reg(reg, bundle, art, json_path="$.kernel_fusion_b1.inductor_fused_triton_kernels", metric_name="drosonav_triton_kernels", value=kf.get("inductor_fused_triton_kernels"), unit="count")
        f_v0 = _reg(reg, bundle, art, json_path="$.blocks[0].mode_summaries.V0_eager.pipelined_cuda_event.mean_us", metric_name="drosonav_b1_v0_us", value=v0["pipelined_cuda_event"]["mean_us"], unit="µs")
        f_v1 = _reg(reg, bundle, art, json_path="$.blocks[0].mode_summaries.V1_hand_cuda_graph.pipelined_cuda_event.mean_us", metric_name="drosonav_b1_v1_us", value=v1["pipelined_cuda_event"]["mean_us"], unit="µs")
        f_v4 = _reg(reg, bundle, art, json_path="$.blocks[0].mode_summaries.V4_triton_hand_cuda_graph.pipelined_cuda_event.mean_us", metric_name="drosonav_b1_v4_us", value=v4["pipelined_cuda_event"]["mean_us"], unit="µs")
        f_sp_e = _reg(reg, bundle, art, json_path="$.blocks[0].mode_summaries.V4_triton_hand_cuda_graph.speedup_pipelined_vs_eager.point_estimate", metric_name="drosonav_b1_v4_speedup_vs_eager", value=v4["speedup_pipelined_vs_eager"]["point_estimate"], unit="x")
        f_sp_g = _reg(reg, bundle, art, json_path="$.blocks[0].mode_summaries.V4_triton_hand_cuda_graph.speedup_pipelined_vs_aten_graph.point_estimate", metric_name="drosonav_b1_v4_speedup_vs_v1", value=v4["speedup_pipelined_vs_aten_graph"]["point_estimate"], unit="x")
        f_diff = _reg(reg, bundle, art, json_path="$.blocks[0].mode_summaries.V4_triton_hand_cuda_graph.parity_50step.max_abs_command_diff", metric_name="drosonav_b1_v4_50step_diff", value=v4["parity_50step"]["max_abs_command_diff"], unit="")
        _add_finding(
            findings,
            category=BottleneckCategory.LAUNCH_BOUND_DISPATCH,
            severity="CRITICAL",
            title=f"DrosoNav B={bs} dispatch and graph timing",
            summary=(
                f"DrosoNav single-step B={bs} inference dispatches {kf.get('eager_aten_dispatch_calls')} eager aten ops [{f_aten.fact_id}] "
                f"({v0['pipelined_cuda_event']['mean_us']:.1f} µs [{f_v0.fact_id}]). Unfused ATen CUDAGraph reaches "
                f"{v1['pipelined_cuda_event']['mean_us']:.1f} µs [{f_v1.fact_id}]; fusing into {kf.get('inductor_fused_triton_kernels')} "
                f"Triton kernels [{f_trit.fact_id}] inside a static CUDAGraph achieves {v4['pipelined_cuda_event']['mean_us']:.1f} µs "
                f"[{f_v4.fact_id}] ({v4['speedup_pipelined_vs_eager']['point_estimate']:.1f}× vs. Eager [{f_sp_e.fact_id}], "
                f"{v4['speedup_pipelined_vs_aten_graph']['point_estimate']:.2f}× vs. ATen CUDAGraph [{f_sp_g.fact_id}], "
                f"50-step max diff={v4['parity_50step']['max_abs_command_diff']:.2e} [{f_diff.fact_id}])."
            ),
            recommendation="Measure closed-loop latency separately from pipelined GPU event timing.",
            bundle=bundle,
            art=art,
            facts=[f_aten, f_trit, f_v0, f_v1, f_v4, f_sp_e, f_sp_g, f_diff],
        )


def _diagnose_drosonav_p2(
    bundle: VerifiedSuiteBundle, art: VerifiedArtifactPayload, reg: FactRegistry, findings: list[DiagnosticFinding]
) -> None:
    p = art.payload
    variants = p.get("variants", {})
    t1 = variants.get("T1_existing_window_graph")
    t3 = variants.get("T3_hybrid_triton_rollout_hardened_graph") or variants.get("T2_hardened_cuda_graph")
    t3_key = "T3_hybrid_triton_rollout_hardened_graph" if "T3_hybrid_triton_rollout_hardened_graph" in variants else "T2_hardened_cuda_graph"
    if t1 and t3:
        s1 = t1["steady_state_summary"]
        s3 = t3["steady_state_summary"]
        opt_share = (s3["optimize_ms_mean"] / s3["total_ms_mean"] * 100.0) if s3["total_ms_mean"] > 0 else 0.0
        f_t1 = _reg(reg, bundle, art, json_path="$.variants.T1_existing_window_graph.steady_state_summary.total_ms_mean", metric_name="drosonav_t1_total_ms", value=s1["total_ms_mean"], unit="ms")
        f_t3 = _reg(reg, bundle, art, json_path=f"$.variants.{t3_key}.steady_state_summary.total_ms_mean", metric_name="drosonav_t3_total_ms", value=s3["total_ms_mean"], unit="ms")
        f_col1 = _reg(reg, bundle, art, json_path="$.variants.T1_existing_window_graph.steady_state_summary.collect_gae_ms_mean", metric_name="drosonav_t1_collect_ms", value=s1["collect_gae_ms_mean"], unit="ms")
        f_col3 = _reg(reg, bundle, art, json_path=f"$.variants.{t3_key}.steady_state_summary.collect_gae_ms_mean", metric_name="drosonav_t3_collect_ms", value=s3["collect_gae_ms_mean"], unit="ms")
        f_opt3 = _reg(reg, bundle, art, json_path=f"$.variants.{t3_key}.steady_state_summary.optimize_ms_mean", metric_name="drosonav_t3_optimize_ms", value=s3["optimize_ms_mean"], unit="ms")
        f_share = _reg(reg, bundle, art, json_path=f"$.variants.{t3_key}.steady_state_summary.optimize_ms_mean#share_pct", metric_name="drosonav_t3_optimize_share_pct", value=opt_share, unit="%")
        f_sp = _reg(reg, bundle, art, json_path=f"$.variants.{t3_key}.speedup_vs_t1_existing_graph.point_estimate", metric_name="drosonav_t3_speedup_vs_t1", value=t3["speedup_vs_t1_existing_graph"]["point_estimate"], unit="x")
        _add_finding(
            findings,
            category=BottleneckCategory.TRAINING_AMDAHL_AND_MEMORY_BOTTLENECK,
            severity="INFO",
            title="Hardened PPO CUDA Graph accelerates rounds while exposing 32-step BPTT as Amdahl bottleneck",
            summary=(
                f"Steady-state PPO round time dropped from {s1['total_ms_mean']:.1f} ms [{f_t1.fact_id}] to "
                f"{s3['total_ms_mean']:.1f} ms [{f_t3.fact_id}] ({t3['speedup_vs_t1_existing_graph']['point_estimate']:.2f}× [{f_sp.fact_id}]), "
                f"with rollout collection cut from {s1['collect_gae_ms_mean']:.1f} ms [{f_col1.fact_id}] to "
                f"{s3['collect_gae_ms_mean']:.1f} ms [{f_col3.fact_id}]. By Amdahl's Law, 32-step BPTT optimization "
                f"({s3['optimize_ms_mean']:.1f} ms [{f_opt3.fact_id}]) now represents {opt_share:.1f}% [{f_share.fact_id}] of round time."
            ),
            recommendation="Use --fast-graphs (--triton-rollout on Linux CUDA) immediately; further gains require fusing 32-step BPTT backward once PyTorch AOTAutograd supports side-stream CUDA Graph backward capture.",
            bundle=bundle,
            art=art,
            facts=[f_t1, f_t3, f_col1, f_col3, f_opt3, f_share, f_sp],
        )


def classify_verified_suite(
    bundle: VerifiedSuiteBundle,
    registry: FactRegistry | None = None,
) -> tuple[FactRegistry, list[DiagnosticFinding]]:
    """Run deterministic bottleneck classification over a verified suite bundle."""
    reg = registry if registry is not None else FactRegistry()
    findings: list[DiagnosticFinding] = []

    for exp_name, art in sorted(bundle.artifacts.items()):
        if exp_name == "exp_e_profiling":
            _diagnose_exp_e(bundle, art, reg, findings)
        elif exp_name == "exp_f_adaptive_precision":
            _diagnose_exp_f(bundle, art, reg, findings)
        elif exp_name == "exp_f2_region_workload":
            _diagnose_exp_f2(bundle, art, reg, findings)
        elif exp_name == "exp_g_baseline_stability":
            _diagnose_exp_g(bundle, art, reg, findings)
        elif exp_name == "exp_g6_isolated_residency":
            _diagnose_exp_g6(bundle, art, reg, findings)
        elif exp_name == "exp_h_linux_compile":
            _diagnose_exp_h(bundle, art, reg, findings)
        elif exp_name == "drosonav_p1_inference_tail_latency":
            _diagnose_drosonav_p1(bundle, art, reg, findings)
        elif exp_name == "drosonav_p2_ppo_training_decomposition":
            _diagnose_drosonav_p2(bundle, art, reg, findings)

    return reg, findings
