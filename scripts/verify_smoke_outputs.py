#!/usr/bin/env python3
"""End-to-end content, provenance, figure, and permission verifier for smoke benchmark outputs."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from vision_bench.provenance import validate_suite_manifest

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _is_positive_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) > 0.0


def _verify_experiment_json(
    exp_name: str,
    json_path: Path,
    *,
    expected_device: str | None,
    expected_model: str | None,
    expected_min_trials: int,
    require_build_metadata: bool,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    info: dict[str, Any] = {"experiment": exp_name, "path": str(json_path)}

    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{exp_name}: failed to parse JSON '{json_path}': {exc}"], info

    if not isinstance(payload, dict):
        return [f"{exp_name}: top-level JSON is not an object"], info

    records = payload.get("records")
    if not isinstance(records, list) or not records:
        errors.append(f"{exp_name}: missing or empty 'records' list")
        return errors, info

    info["num_records"] = len(records)

    # Check actual device
    dev_observed = payload.get("device")
    if dev_observed is None and isinstance(records[0], dict):
        dev_observed = records[0].get("device")
    info["device"] = dev_observed
    if expected_device is not None and dev_observed is not None and not str(dev_observed).startswith(expected_device):
        errors.append(
            f"{exp_name}: device mismatch (expected prefix '{expected_device}', observed '{dev_observed}')"
        )

    # Validate individual records (model, latency, throughput, trial count, backend status)
    trial_fields = {
        "exp_a_batch_scaling": ("raw_trial_means_ms", "raw_trial_ips"),
        "exp_c_region_batching": ("raw_trial_total_ms", "raw_trial_rps"),
        "exp_d_backend_comparison": ("raw_trial_means_ms", "raw_trial_ips"),
    }.get(exp_name)
    ok_records = 0
    ok_backends: set[str] = set()
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            errors.append(f"{exp_name}: records[{idx}] is not a dict")
            continue
        status = rec.get("status", "ok")
        if status != "ok":
            # In GPU smoke test, ONNX Runtime CUDA MUST NOT silently skip or fail!
            if expected_device == "cuda" and rec.get("backend") == "onnxruntime":
                errors.append(
                    f"{exp_name}: records[{idx}] onnxruntime failed/unsupported on CUDA: {rec.get('reason') or status}"
                )
            continue
        ok_records += 1

        if expected_device is not None:
            device = rec.get("device")
            if device != expected_device and not (
                expected_device == "cuda" and isinstance(device, str)
                and device.startswith("cuda:") and device[5:].isdigit()
            ):
                errors.append(f"{exp_name}: records[{idx}] device mismatch (expected '{expected_device}', got {device!r})")
        if expected_model is not None and rec.get("model") != expected_model:
            errors.append(
                f"{exp_name}: records[{idx}] model mismatch (expected '{expected_model}', got {rec.get('model')!r})"
            )

        # Verify finite positive latency and throughput metrics across Exp A / C / D / E / F / G schemas
        lat_candidates = [
            rec.get("latency_ms_mean"),
            rec.get("steady_latency_ms_mean"),
            rec.get("total_ms_mean"),
            rec.get("latency_mean_ms"),
            rec.get("steady_latency_mean_ms"),
            rec.get("latency_ms"),
            (rec.get("latency_ms") or {}).get("mean") if isinstance(rec.get("latency_ms"), dict) else None,
            (rec.get("steady_latency_ms") or {}).get("mean") if isinstance(rec.get("steady_latency_ms"), dict) else None,
            (rec.get("total_latency_ms") or {}).get("mean") if isinstance(rec.get("total_latency_ms"), dict) else None,
        ]
        if not any(_is_positive_finite(v) for v in lat_candidates):
            errors.append(f"{exp_name}: records[{idx}] has no finite positive latency measurement")

        tput_candidates = [
            rec.get("throughput_mean_ips"),
            rec.get("regions_per_sec_mean"),
            rec.get("throughput_ips_mean"),
            rec.get("throughput_rps_mean"),
            rec.get("images_per_sec"),
            rec.get("regions_per_sec"),
            (rec.get("throughput_ips") or {}).get("mean") if isinstance(rec.get("throughput_ips"), dict) else None,
            (rec.get("throughput_rps") or {}).get("mean") if isinstance(rec.get("throughput_rps"), dict) else None,
        ]
        if not any(_is_positive_finite(v) for v in tput_candidates):
            errors.append(f"{exp_name}: records[{idx}] has no finite positive throughput measurement")

        # Both raw series must be present and refer to the same trials.
        if trial_fields:
            latency, throughput = (rec.get(key) for key in trial_fields)
            if not isinstance(latency, list) or not isinstance(throughput, list):
                errors.append(f"{exp_name}: records[{idx}] missing raw trial series {trial_fields}")
            elif len(latency) != len(throughput) or rec.get("num_trials", len(latency)) != len(latency):
                errors.append(f"{exp_name}: records[{idx}] inconsistent trial counts")

        for raw_key in ("raw_trial_means_ms", "raw_trial_total_ms", "raw_trial_ips", "raw_trial_rps"):
            raw_vals = rec.get(raw_key)
            if isinstance(raw_vals, list):
                if len(raw_vals) < expected_min_trials:
                    errors.append(
                        f"{exp_name}: records[{idx}].{raw_key} has {len(raw_vals)} trials (< {expected_min_trials})"
                    )
                if not all(_is_positive_finite(v) for v in raw_vals):
                    errors.append(f"{exp_name}: records[{idx}].{raw_key} contains non-positive or non-finite value")

        # If GPU backend_comparison record for onnxruntime, confirm actual CUDAExecutionProvider
        if expected_device == "cuda" and rec.get("backend") == "onnxruntime":
            eff_p = rec.get("actual_provider") or rec.get("effective_provider") or rec.get("actual_backend") or ""
            if "CUDAExecutionProvider" not in str(eff_p):
                errors.append(
                    f"{exp_name}: records[{idx}] onnxruntime on CUDA did not report CUDAExecutionProvider (got '{eff_p}')"
                )
        if rec.get("backend"):
            ok_backends.add(str(rec["backend"]))

    if ok_records == 0:
        errors.append(f"{exp_name}: zero successful ('ok') measurement records found")
    if exp_name == "exp_d_backend_comparison" and expected_device == "cuda":
        if "pytorch_eager" not in ok_backends:
            errors.append(f"{exp_name}: expected at least one ok 'pytorch_eager' CUDA record")
        if "onnxruntime" not in ok_backends:
            errors.append(f"{exp_name}: expected at least one ok 'onnxruntime' CUDAExecutionProvider record")
    info["ok_records"] = ok_records
    if ok_backends:
        info["ok_backends"] = sorted(ok_backends)

    # Check provenance_ref & deployment_context
    pref = payload.get("provenance_ref")
    if not isinstance(pref, dict) or not pref.get("run_id"):
        errors.append(f"{exp_name}: missing provenance_ref.run_id")
    else:
        dctx = pref.get("deployment_context")
        if not isinstance(dctx, dict):
            errors.append(f"{exp_name}: missing provenance_ref.deployment_context")
        else:
            bm = dctx.get("build_metadata", {})
            rt = dctx.get("runtime_metadata", {})
            info["build_image_variant"] = bm.get("image_variant")
            info["constraints_sha256"] = bm.get("constraints_sha256")
            info["in_container"] = rt.get("in_container")
            if require_build_metadata:
                if not bm.get("available"):
                    errors.append(f"{exp_name}: expected container build_metadata.available=True")
                if not bm.get("constraints_sha256") or bm.get("constraints_sha256") == "unavailable":
                    errors.append(f"{exp_name}: missing container build_metadata.constraints_sha256")

    return errors, info


def verify_smoke_outputs(
    output_dir: Path,
    *,
    expected_device: str | None = None,
    expected_model: str | None = None,
    expected_min_trials: int = 3,
    expected_experiments: list[str] | None = None,
    require_report: bool = True,
    require_figures: bool = True,
    require_build_metadata: bool = False,
    check_host_writable: bool = True,
) -> dict[str, Any]:
    """Perform strict semantic, provenance, figure, and permission validation of smoke outputs."""
    errors: list[str] = []
    details: dict[str, Any] = {"output_dir": str(output_dir)}

    # 1. Provenance & SHA-256 checksum validation
    audit = validate_suite_manifest(output_dir)
    details["provenance"] = {
        "is_valid": audit.is_valid,
        "has_suite_manifest": audit.has_suite_manifest,
        "artifacts_verified": audit.artifacts_verified,
        "artifacts_checked": audit.artifacts_checked,
        "experiments_audited": audit.experiments_audited,
        "warnings": audit.warnings,
        "errors": audit.errors,
    }
    if not audit.is_valid or audit.artifacts_verified == 0:
        errors.append(
            f"Provenance audit failed: valid={audit.is_valid}, verified={audit.artifacts_verified}/{audit.artifacts_checked}, errors={audit.errors}"
        )

    manifest_path = output_dir / "suite_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    exps_map = manifest.get("experiments", {})

    if expected_experiments:
        for exp_name in expected_experiments:
            if exp_name not in exps_map:
                errors.append(f"Expected experiment '{exp_name}' missing from suite_manifest.json")

    # 2. Content validation of every active registered experiment raw_json
    exp_checks: dict[str, Any] = {}
    for exp_name, entry in sorted(exps_map.items()):
        prim = entry.get("primary_artifact")
        if not prim:
            errors.append(f"{exp_name}: missing primary_artifact in suite_manifest.json")
            continue
        raw_path = output_dir / prim
        exp_errs, exp_info = _verify_experiment_json(
            exp_name,
            raw_path,
            expected_device=expected_device,
            expected_model=expected_model,
            expected_min_trials=expected_min_trials,
            require_build_metadata=require_build_metadata,
        )
        errors.extend(exp_errs)
        exp_checks[exp_name] = exp_info
    details["experiments"] = exp_checks

    # 3. Markdown report content check
    report_path = output_dir / "report.md"
    if require_report:
        if not report_path.exists():
            errors.append(f"Formal report missing: '{report_path}'")
        else:
            txt = report_path.read_text(encoding="utf-8")
            details["report_bytes"] = len(txt.encode("utf-8"))
            if len(txt.strip()) < 200:
                errors.append(f"Formal report '{report_path}' appears unexpectedly short ({len(txt)} chars)")
            if "UNVERIFIED DIAGNOSTIC REPORT" in txt:
                errors.append("Formal report contains UNVERIFIED diagnostic banner")
            if "## Experiment" not in txt:
                errors.append("Formal report missing '## Experiment' measurement sections")

    # 4. Figure readability & non-empty check (SVG + PNG)
    figs_dir = output_dir / "figures"
    if require_figures:
        pngs = sorted(figs_dir.glob("*.png")) if figs_dir.exists() else []
        svgs = sorted(figs_dir.glob("*.svg")) if figs_dir.exists() else []
        details["figures"] = {"png_count": len(pngs), "svg_count": len(svgs)}
        if not pngs or not svgs:
            errors.append(f"Expected non-empty PNG and SVG figures in '{figs_dir}' (got {len(pngs)} PNG, {len(svgs)} SVG)")
        for p in pngs:
            raw_b = p.read_bytes()
            if len(raw_b) < 1000 or not raw_b.startswith(PNG_SIGNATURE):
                errors.append(f"Invalid or empty PNG figure: '{p}' ({len(raw_b)} bytes)")
        for s in svgs:
            s_txt = s.read_text(encoding="utf-8", errors="ignore")
            if len(s_txt) < 200 or "<svg" not in s_txt:
                errors.append(f"Invalid or empty SVG figure: '{s}'")

    # 5. Host permission & non-root usability check
    if check_host_writable:
        try:
            probe = output_dir / f".host_perm_check_{os.getpid()}_{int(time.time() * 1000)}.tmp"
            probe.write_text("ok\n", encoding="utf-8")
            probe.unlink()
            # Also confirm report.md and suite_manifest.json are readable by host user
            if report_path.exists():
                _ = report_path.read_bytes()
            if manifest_path.exists():
                _ = manifest_path.read_bytes()
            details["host_permissions_ok"] = True
        except OSError as exc:
            details["host_permissions_ok"] = False
            errors.append(f"Host user cannot read/write inside output directory '{output_dir}': {exc}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify smoke benchmark output content, provenance, figures, and permissions.")
    parser.add_argument("--output-dir", required=True, type=str)
    parser.add_argument("--expected-device", default=None, type=str)
    parser.add_argument("--expected-model", default=None, type=str)
    parser.add_argument("--expected-min-trials", default=3, type=int)
    parser.add_argument("--expected-experiments", default=None, type=str, help="Comma-separated expected experiment names.")
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--require-build-metadata", action="store_true")
    parser.add_argument("--skip-host-perm-check", action="store_true")
    parser.add_argument("--summary-out", default=None, type=str)
    args = parser.parse_args(argv)

    exp_list = (
        [e.strip() for e in args.expected_experiments.split(",") if e.strip()]
        if args.expected_experiments
        else None
    )
    res = verify_smoke_outputs(
        Path(args.output_dir),
        expected_device=args.expected_device,
        expected_model=args.expected_model,
        expected_min_trials=args.expected_min_trials,
        expected_experiments=exp_list,
        require_report=not args.no_report,
        require_figures=not args.no_figures,
        require_build_metadata=args.require_build_metadata,
        check_host_writable=not args.skip_host_perm_check,
    )
    out_json = json.dumps(res, indent=2, sort_keys=True)
    print(out_json)
    if args.summary_out:
        out_p = Path(args.summary_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(out_json + "\n")
    if not res["ok"]:
        for err in res["errors"]:
            print(f"ERROR: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
