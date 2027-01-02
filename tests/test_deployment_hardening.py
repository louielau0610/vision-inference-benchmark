"""Deployment, doctor probe, container provenance, fault-injection, and smoke-verifier tests."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from vision_bench.cli import main as cli_main
from vision_bench.env_info import (
    _load_build_metadata,
    collect_environment_info,
    probe_nvml_telemetry,
    probe_onnxruntime_cuda,
    probe_output_dir_writability,
    run_environment_doctor,
)
from vision_bench.provenance import (
    assert_not_protected_historical_dir,
    validate_suite_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


# ---------------------------------------------------------------------------
# A. Environment, Backend Probes & Dependency Fault Injection
# ---------------------------------------------------------------------------


def test_doctor_cpu_mode_passes_without_gpu_and_fails_on_require_cuda(tmp_path: Path) -> None:
    """Normal CPU doctor exits 0 with UNAVAILABLE CUDA; --require-cuda fails fast with exit code 2."""
    with (
        patch("vision_bench.env_info.torch.cuda.is_available", return_value=False),
        patch("vision_bench.env_info._detect_nvidia_driver", return_value=None),
        patch("vision_bench.env_info._detect_ort_package", return_value=("onnxruntime", "1.23.2", None)),
        patch("vision_bench.env_info._detect_ort_providers", return_value=["CPUExecutionProvider"]),
        patch("vision_bench.env_info._dist_version", side_effect=lambda n: None if n in ("nvidia-ml-py", "pynvml") else "1.0"),
        patch("vision_bench.env_info._safe_version", side_effect=lambda m: None if m in ("tensorrt", "open_clip") else "1.0"),
        patch(
            "vision_bench.env_info.probe_nvml_telemetry",
            return_value=(False, "nvidia-ml-py not installed", {"failure_category": "missing_package"}),
        ),
    ):
        json_out = tmp_path / "env dir" / "doctor_cpu.json"
        rc_ok = cli_main(["doctor", "--output-dir", str(tmp_path / "new out"), "--json-out", str(json_out)])
        assert rc_ok == 0
        assert json_out.exists()
        data = json.loads(json_out.read_text(encoding="utf-8"))
        assert data["doctor_status"] == "PASS"
        checks = {c["name"]: c for c in data["diagnostic_checks"]}
        assert checks["cuda_visibility"]["status"] == "UNAVAILABLE"
        assert checks["cuda_execution"]["status"] == "SKIPPED"
        assert checks["nvml_telemetry"]["status"] == "UNAVAILABLE"
        assert checks["output_dir_writability"]["status"] == "PASS"
        # Non-existent --output-dir should not have been created by read-only doctor
        assert not (tmp_path / "new out").exists()

        # Explicit --require-cuda MUST return non-zero (2)
        rc_cuda = cli_main(["doctor", "--require-cuda"])
        assert rc_cuda == 2

        # Explicit --require-onnx-cuda MUST return non-zero (2)
        rc_ort = cli_main(["doctor", "--require-onnx-cuda"])
        assert rc_ort == 2

        # Explicit --require-telemetry MUST return non-zero (2)
        rc_tel = cli_main(["doctor", "--require-telemetry"])
        assert rc_tel == 2


def test_doctor_detects_ort_cuda_unavailable_and_silent_cpu_fallback() -> None:
    """If ORT imports cleanly but CUDAExecutionProvider is absent or falls back to CPU, probe MUST fail."""
    fake_ort = MagicMock()
    fake_ort.get_available_providers.return_value = ["CPUExecutionProvider"]
    with patch.dict(sys.modules, {"onnxruntime": fake_ort}):
        ok, detail, _ = probe_onnxruntime_cuda()
        assert ok is False
        assert "unavailable" in detail.lower()

    # Silent fallback: CUDAExecutionProvider listed as available, yet InferenceSession returns only CPU!
    fake_sess = MagicMock()
    fake_sess.get_providers.return_value = ["CPUExecutionProvider"]
    fake_ort_fb = MagicMock()
    fake_ort_fb.get_available_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    fake_ort_fb.InferenceSession.return_value = fake_sess
    with patch.dict(sys.modules, {"onnxruntime": fake_ort_fb}):
        ok_fb, detail_fb, _ = probe_onnxruntime_cuda()
        assert ok_fb is False
        assert "silently fell back" in detail_fb.lower()

        with patch("vision_bench.env_info.torch.cuda.is_available", return_value=True), \
             patch("vision_bench.env_info.probe_cuda_execution", return_value=(True, "ok", {})), \
             patch("vision_bench.env_info.probe_nvml_telemetry", return_value=(True, "ok", {})), \
             patch("vision_bench.env_info.torch.cuda.device_count", return_value=0):
            rep = run_environment_doctor(require_onnx_cuda=True)
            assert rep.doctor_status == "FAIL"
            by_name = {c.name: c for c in rep.diagnostic_checks}
            assert by_name["onnxruntime_backend"].status == "FAIL"


def test_doctor_distinguishes_nvml_permission_denied_and_missing_package() -> None:
    """NVML permission errors are diagnosed clearly and fail only when --require-telemetry is set."""
    with patch("vision_bench.telemetry.backends.NVMLTelemetryBackend.open", side_effect=PermissionError("NVML access denied")):
        ok, detail, metrics = probe_nvml_telemetry()
        assert ok is False
        assert metrics["failure_category"] == "permission_denied"
        assert "permission_denied" in detail

    with (
        patch("vision_bench.env_info.torch.cuda.is_available", return_value=False),
        patch("vision_bench.env_info._detect_ort_package", return_value=("onnxruntime", "1.23.2", None)),
        patch("vision_bench.env_info._detect_ort_providers", return_value=["CPUExecutionProvider"]),
        patch("vision_bench.env_info.probe_nvml_telemetry", return_value=(False, "permission_denied", {"failure_category": "permission_denied"})),
    ):
        rep_opt = run_environment_doctor(require_telemetry=False)
        assert rep_opt.doctor_status == "PASS"
        rep_req = run_environment_doctor(require_telemetry=True)
        assert rep_req.doctor_status == "FAIL"
        by_name = {c.name: c for c in rep_req.diagnostic_checks}
        assert by_name["nvml_telemetry"].status == "FAIL"


def test_dependency_consistency_rejects_dual_onnxruntime_installation() -> None:
    """Simultaneous onnxruntime + onnxruntime-gpu MUST fail both check_env_consistency and doctor."""
    import check_env_consistency

    with patch.object(
        check_env_consistency,
        "_dist_version",
        side_effect=lambda name: "1.23.2" if name in ("onnxruntime", "onnxruntime-gpu") else "1.0.0",
    ):
        res = check_env_consistency.check_environment_consistency(variant="auto", run_pip_check=False)
        assert res["ok"] is False
        assert any("Conflicting ONNX Runtime" in e for e in res["errors"])

    with (
        patch("vision_bench.env_info.torch.cuda.is_available", return_value=False),
        patch("vision_bench.env_info._detect_ort_package", return_value=("conflict_both", "1.23.2", "1.23.2")),
    ):
        rep = run_environment_doctor()
        assert rep.doctor_status == "FAIL"
        by_name = {c.name: c for c in rep.diagnostic_checks}
        assert by_name["dependency_consistency"].status == "FAIL"


def test_cli_run_requesting_cuda_on_cpu_host_fails_fast_without_fallback(tmp_path: Path) -> None:
    """Requesting --device cuda when CUDA is unavailable MUST exit non-zero and create no output."""
    out_dir = tmp_path / "should_not_exist"
    with patch("vision_bench.metrics.timing.torch.cuda.is_available", return_value=False):
        rc = cli_main(
            [
                "run",
                "--config",
                str(REPO_ROOT / "configs" / "docker_cpu_smoke.yaml"),
                "--device",
                "cuda",
                "--output-dir",
                str(out_dir),
            ]
        )
    assert rc == 2
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# B. Container Provenance, Secret Redaction & Filesystem Fault Injection
# ---------------------------------------------------------------------------


def test_container_build_metadata_separates_build_vs_runtime_and_excludes_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Build-time metadata populates git SHA without .git and never leaks secret env vars."""
    meta_path = tmp_path / "build-metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "source_git_commit": "8811d24c63af1ce4fc08b5e1daca9fad29cf2d90",
                "source_git_dirty": False,
                "source_git_branch": "main",
                "image_tag": "vision-inference-benchmark:cpu",
                "image_variant": "cpu",
                "base_image": "python:3.11.11-slim-bookworm",
                "constraints_file": "constraints/cpu.txt",
                "constraints_sha256": "a" * 64,
                "build_date_utc": "2027-01-01T00:00:00Z",
                "python_version_at_build": "3.11.11",
                "SECRET_TOKEN": "must_never_be_loaded",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_super_secret_should_never_appear")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws_super_secret_should_never_appear")

    bm = _load_build_metadata(meta_path)
    assert bm["available"] is True
    assert bm["image_variant"] == "cpu"
    assert bm["constraints_sha256"] == "a" * 64
    assert "SECRET_TOKEN" not in bm

    # Simulate container with no .git directory
    with patch("vision_bench.env_info.subprocess.check_output", side_effect=FileNotFoundError("no git")):
        rep = collect_environment_info(work_dir=tmp_path, build_metadata_path=meta_path)
    assert rep.git_commit == "8811d24c63af1ce4fc08b5e1daca9fad29cf2d90"
    assert rep.git_dirty is False
    assert rep.git_status_note == "build_metadata_clean"
    serialized = rep.to_json()
    assert "ghp_super_secret" not in serialized
    assert "aws_super_secret" not in serialized
    assert "must_never_be_loaded" not in serialized


def test_protected_historical_directories_cannot_be_overwritten(monkeypatch: pytest.MonkeyPatch) -> None:
    """Attempting to target results/full_gpu, baseline_stability, or baseline_stability_g6 fails fast."""
    monkeypatch.delenv("VISION_BENCH_ALLOW_HISTORICAL_WRITE", raising=False)
    for subdir in ("full_gpu", "baseline_stability", "baseline_stability_g6"):
        protected = REPO_ROOT / "results" / subdir
        with pytest.raises(PermissionError, match="protected historical"):
            assert_not_protected_historical_dir(protected)
        rc = cli_main(
            [
                "run",
                "--config",
                str(REPO_ROOT / "configs" / "docker_cpu_smoke.yaml"),
                "--device",
                "cpu",
                "--output-dir",
                str(protected),
            ]
        )
        assert rc == 2


def test_readonly_output_directory_and_unwritable_json_out_fail_cleanly(tmp_path: Path) -> None:
    """Read-only output directory fails cleanly in both doctor and benchmark runner."""
    ro_dir = tmp_path / "readonly_out"
    ro_dir.mkdir()

    # Path exists as a regular file instead of directory -> must fail writability probe cleanly
    file_not_dir = tmp_path / "not_a_dir"
    file_not_dir.write_text("file", encoding="utf-8")
    ok_file, detail_file = probe_output_dir_writability(file_not_dir)
    assert ok_file is False
    assert "not a directory" in detail_file

    # Simulated PermissionError on write probe -> doctor & run return non-zero exit code 2
    with patch("pathlib.Path.write_text", side_effect=PermissionError("Read-only file system")):
        ok_ro, detail_ro = probe_output_dir_writability(ro_dir)
        assert ok_ro is False
        assert "Permission denied" in detail_ro

        rc_doc = cli_main(["doctor", "--output-dir", str(ro_dir)])
        assert rc_doc == 2

        rc_run = cli_main(
            [
                "run",
                "--config",
                str(REPO_ROOT / "configs" / "docker_cpu_smoke.yaml"),
                "--device",
                "cpu",
                "--output-dir",
                str(ro_dir),
            ]
        )
        assert rc_run == 2


# ---------------------------------------------------------------------------
# C. Smoke Output Content Verifier & Artifact Fault Injection
# ---------------------------------------------------------------------------


def _build_valid_smoke_dir(tmp_path: Path) -> Path:
    """Run a tiny real CPU synthetic Experiment A + report into tmp_path for fault-injection tests."""
    from vision_bench.benchmarks.runner import run_benchmark_suite
    from vision_bench.config import load_config
    from vision_bench.visualization.plots import generate_all_reports_and_figures

    out_dir = tmp_path / "smoke with spaces"
    cfg = load_config(REPO_ROOT / "configs" / "docker_cpu_smoke.yaml")
    cfg.device = "cpu"
    cfg.output_dir = str(out_dir)
    cfg.data_dir = str(tmp_path / "data")
    cfg.cache_dir = str(tmp_path / "cache")
    cfg.batch_scaling.batch_sizes = [1, 2]
    cfg.batch_scaling.timed_iters = 2
    cfg.batch_scaling.num_trials = 3
    cfg.region_batching.enabled = False
    cfg.backend_comparison.enabled = False

    run_benchmark_suite(cfg, only_experiment="exp_a")
    generate_all_reports_and_figures(out_dir, figures_dir=out_dir / "figures")
    return out_dir


def test_smoke_verifier_passes_valid_run_and_catches_all_integrity_and_semantic_faults(tmp_path: Path) -> None:
    """End-to-end content verifier validates real run + rejects missing files, tampered JSON/CSV/provenance, and device mismatch."""
    import verify_smoke_outputs

    base_dir = _build_valid_smoke_dir(tmp_path)

    # 0. Valid run passes completely (including path with spaces & repeated run idempotency)
    res_ok = verify_smoke_outputs.verify_smoke_outputs(
        base_dir,
        expected_device="cpu",
        expected_model="mobilenet_v3_large",
        expected_min_trials=3,
        expected_experiments=["exp_a_batch_scaling"],
    )
    assert res_ok["ok"] is True, res_ok["errors"]
    assert res_ok["details"]["host_permissions_ok"] is True
    assert res_ok["details"]["figures"]["png_count"] >= 1
    assert res_ok["details"]["figures"]["svg_count"] >= 1

    # Confirm deployment_context was written to run provenance
    manifest = json.loads((base_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    run_id = manifest["experiments"]["exp_a_batch_scaling"]["run_id"]
    prov = json.loads((base_dir / "runs" / run_id / "provenance.json").read_text(encoding="utf-8"))
    assert "deployment_context" in prov
    assert prov["deployment_context"]["runtime_metadata"]["effective_device"] == "cpu"

    # Helper to copy base_dir into isolated fault subdirectory
    def _clone(name: str) -> Path:
        import shutil

        dst = tmp_path / name
        shutil.copytree(base_dir, dst)
        return dst

    # 1. Fault: Wrong expected device (claiming CUDA when actual run executed on CPU)
    res_dev = verify_smoke_outputs.verify_smoke_outputs(
        base_dir, expected_device="cuda", expected_model="mobilenet_v3_large", expected_min_trials=3
    )
    assert res_dev["ok"] is False
    assert any("device mismatch" in e for e in res_dev["errors"])

    # 2. Fault: Missing expected experiment (incomplete suite)
    res_inc = verify_smoke_outputs.verify_smoke_outputs(
        base_dir,
        expected_device="cpu",
        expected_experiments=["exp_a_batch_scaling", "exp_d_backend_comparison"],
    )
    assert res_inc["ok"] is False
    assert any("exp_d_backend_comparison" in e for e in res_inc["errors"])

    # 3. Fault: Deleting required CSV output file
    d_del = _clone("fault_deleted_csv")
    (d_del / "exp_a_batch_scaling.csv").unlink()
    r_del = verify_smoke_outputs.verify_smoke_outputs(d_del, expected_device="cpu")
    assert r_del["ok"] is False

    # 4. Fault: Modifying a measurement value inside benchmark JSON
    d_json = _clone("fault_tampered_json")
    jp = d_json / "exp_a_batch_scaling.json"
    jdata = json.loads(jp.read_text(encoding="utf-8"))
    jdata["records"][0]["raw_trial_means_ms"][0] = 999999.0
    jp.write_text(json.dumps(jdata, indent=2) + "\n", encoding="utf-8")
    r_json = verify_smoke_outputs.verify_smoke_outputs(d_json, expected_device="cpu")
    assert r_json["ok"] is False

    # 5. Fault: Modifying CSV file
    d_csv = _clone("fault_tampered_csv")
    cp = d_csv / "exp_a_batch_scaling.csv"
    cp.write_text(cp.read_text(encoding="utf-8") + "# tampered\n", encoding="utf-8")
    r_csv = verify_smoke_outputs.verify_smoke_outputs(d_csv, expected_device="cpu")
    assert r_csv["ok"] is False

    # 6. Fault: Corrupting provenance.json
    d_prov = _clone("fault_corrupt_prov")
    (d_prov / "runs" / run_id / "provenance.json").write_text("{corrupt json", encoding="utf-8")
    r_prov = verify_smoke_outputs.verify_smoke_outputs(d_prov, expected_device="cpu")
    assert r_prov["ok"] is False

    # 7. Fault: Insufficient trials vs expected_min_trials
    r_trials = verify_smoke_outputs.verify_smoke_outputs(base_dir, expected_device="cpu", expected_min_trials=10)
    assert r_trials["ok"] is False
    assert any("trials (< 10)" in e for e in r_trials["errors"])


# ---------------------------------------------------------------------------
# D. Static Deployment Hygiene & Historical Schema Backwards Compatibility
# ---------------------------------------------------------------------------


def test_docker_constraints_and_compose_security_contracts() -> None:
    """Verify pinned base images, non-root user, single-variant constraints, and safe compose config."""
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "python:3.11.11-slim-bookworm" in dockerfile
    assert "nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04" in dockerfile
    assert ":latest" not in dockerfile
    assert "USER ${BENCH_UID}:${BENCH_GID}" in dockerfile
    assert "check_env_consistency.py --variant cpu" in dockerfile
    assert "check_env_consistency.py --variant cuda" in dockerfile
    assert "ENTRYPOINT" in dockerfile

    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    for excluded in (".git", "results", "data", "cache", "weights", ".env"):
        assert excluded in dockerignore

    compose = (REPO_ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "privileged: true" not in compose
    assert "docker.sock" not in compose
    assert "/workspace/historical_results:ro" in compose

    cpu_req = (REPO_ROOT / "constraints" / "cpu.txt").read_text(encoding="utf-8")
    cuda_req = (REPO_ROOT / "constraints" / "cuda.txt").read_text(encoding="utf-8")
    assert "torch==2.14.1+cpu" in cpu_req
    assert "onnxruntime==" in cpu_req
    assert "onnxruntime-gpu==" not in cpu_req
    assert "torch==2.14.1+cu126" in cuda_req
    assert "onnxruntime-gpu==" in cuda_req
    assert "nvidia-ml-py==" in cuda_req
    assert "\nonnxruntime==" not in cuda_req


def test_historical_provenance_schema_backwards_compatibility() -> None:
    """All three preserved historical suites without deployment_context still pass validation 100%."""
    for subdir, expected_count in (
        ("full_gpu", 20),
        ("baseline_stability", 9),
        ("baseline_stability_g6", 8),
    ):
        p = REPO_ROOT / "results" / subdir
        if not p.exists():
            pytest.skip(f"{p} not present")
        audit = validate_suite_manifest(p)
        assert audit.is_valid is True, f"{subdir}: {audit.errors}"
        assert audit.artifacts_verified == expected_count
        assert audit.artifacts_checked == expected_count


def test_interrupted_experiment_preserves_prior_completed_slot(tmp_path: Path) -> None:
    """An exception mid-run records status='failed' in history without clobbering a prior completed run."""
    from vision_bench.benchmarks.runner import _execute_tracked_experiment

    env = collect_environment_info(work_dir=tmp_path)
    out_dir = tmp_path / "interrupt_test"
    out_dir.mkdir()

    # First run succeeds
    _execute_tracked_experiment(
        output_dir=out_dir,
        suite_name="test",
        experiment_name="exp_a_batch_scaling",
        json_filename="exp_a_batch_scaling.json",
        csv_filename="exp_a_batch_scaling.csv",
        device_str="cpu",
        requested_device="cpu",
        seed=42,
        env=env,
        resolved_config={"suite": {"device": "cpu"}},
        measurement_protocol={"num_trials": 1},
        models=["mobilenet_v3_large"],
        dataset="synthetic",
        precision_modes=["fp32"],
        run_fn=lambda: {"device": "cpu", "records": [{"model": "mobilenet_v3_large", "latency_mean_ms": 1.0, "throughput_ips_mean": 100.0}]},
    )
    m_before = copy.deepcopy(json.loads((out_dir / "suite_manifest.json").read_text(encoding="utf-8")))
    first_run_id = m_before["experiments"]["exp_a_batch_scaling"]["run_id"]

    # Second run interrupts mid-execution
    with pytest.raises(RuntimeError, match="simulated crash"):
        _execute_tracked_experiment(
            output_dir=out_dir,
            suite_name="test",
            experiment_name="exp_a_batch_scaling",
            json_filename="exp_a_batch_scaling.json",
            csv_filename="exp_a_batch_scaling.csv",
            device_str="cpu",
            requested_device="cpu",
            seed=42,
            env=env,
            resolved_config={"suite": {"device": "cpu"}},
            measurement_protocol={"num_trials": 1},
            models=["mobilenet_v3_large"],
            dataset="synthetic",
            precision_modes=["fp32"],
            run_fn=lambda: (_ for _ in ()).throw(RuntimeError("simulated crash")),
        )

    m_after = json.loads((out_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    assert m_after["experiments"]["exp_a_batch_scaling"]["run_id"] == first_run_id
    assert any(h["status"] == "failed" for h in m_after["run_history"])
    audit = validate_suite_manifest(out_dir)
    assert audit.is_valid is True


def test_repeated_run_into_same_output_dir_preserves_provenance_integrity(tmp_path: Path) -> None:
    """Running twice into the same output directory creates distinct run_ids and keeps provenance valid."""
    from vision_bench.benchmarks.runner import _execute_tracked_experiment

    env = collect_environment_info(work_dir=tmp_path)
    out_dir = tmp_path / "repeated_dir"
    out_dir.mkdir()

    for trial_ms in (1.5, 1.4):
        _execute_tracked_experiment(
            output_dir=out_dir,
            suite_name="test",
            experiment_name="exp_a_batch_scaling",
            json_filename="exp_a_batch_scaling.json",
            csv_filename="exp_a_batch_scaling.csv",
            device_str="cpu",
            requested_device="cpu",
            seed=42,
            env=env,
            resolved_config={"suite": {"device": "cpu"}},
            measurement_protocol={"num_trials": 3},
            models=["mobilenet_v3_large"],
            dataset="synthetic",
            precision_modes=["fp32"],
            run_fn=lambda ms=trial_ms: {
                "device": "cpu",
                "records": [
                    {
                        "model": "mobilenet_v3_large",
                        "latency_ms_mean": ms,
                        "throughput_mean_ips": 1000.0 / ms,
                        "raw_trial_means_ms": [ms, ms, ms],
                    }
                ],
            },
        )

    manifest = json.loads((out_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["run_history"]) == 2
    assert len({h["run_id"] for h in manifest["run_history"]}) == 2
    audit = validate_suite_manifest(out_dir)
    assert audit.is_valid is True


def test_verify_smoke_outputs_rejects_missing_cuda_ort_and_nonfinite_latency(tmp_path: Path) -> None:
    """GPU smoke content verifier rejects missing ORT CUDAExecutionProvider and non-positive/NaN latencies."""
    import verify_smoke_outputs

    exp_d_path = tmp_path / "exp_d_backend_comparison.json"
    # Missing onnxruntime record entirely on CUDA -> must fail
    exp_d_path.write_text(
        json.dumps(
            {
                "device": "cuda",
                "records": [
                    {
                        "model": "mobilenet_v3_large",
                        "backend": "pytorch_eager",
                        "status": "ok",
                        "steady_latency_ms_mean": 1.2,
                        "throughput_mean_ips": 800.0,
                        "raw_trial_means_ms": [1.2, 1.2, 1.2],
                    }
                ],
                "provenance_ref": {"run_id": "r1", "deployment_context": {"build_metadata": {}, "runtime_metadata": {}}},
            }
        ),
        encoding="utf-8",
    )
    errs, _ = verify_smoke_outputs._verify_experiment_json(
        "exp_d_backend_comparison",
        exp_d_path,
        expected_device="cuda",
        expected_model="mobilenet_v3_large",
        expected_min_trials=3,
        require_build_metadata=False,
    )
    assert any("onnxruntime" in e for e in errs)

    # ORT silently fell back to CPUExecutionProvider + non-positive latency -> must catch both
    exp_d_path.write_text(
        json.dumps(
            {
                "device": "cuda",
                "records": [
                    {
                        "model": "mobilenet_v3_large",
                        "backend": "onnxruntime",
                        "actual_provider": "CPUExecutionProvider",
                        "status": "ok",
                        "steady_latency_ms_mean": 0.0,
                        "throughput_mean_ips": 800.0,
                        "raw_trial_means_ms": [0.0, 1.0, 1.0],
                    }
                ],
                "provenance_ref": {"run_id": "r1", "deployment_context": {"build_metadata": {}, "runtime_metadata": {}}},
            }
        ),
        encoding="utf-8",
    )
    errs2, _ = verify_smoke_outputs._verify_experiment_json(
        "exp_d_backend_comparison",
        exp_d_path,
        expected_device="cuda",
        expected_model="mobilenet_v3_large",
        expected_min_trials=3,
        require_build_metadata=False,
    )
    assert any("CUDAExecutionProvider" in e for e in errs2)
    assert any("finite positive latency" in e for e in errs2)


def test_protected_historical_subdir_guard_does_not_create_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarding a nonexistent child under results/full_gpu fails without creating the directory."""
    monkeypatch.delenv("VISION_BENCH_ALLOW_HISTORICAL_WRITE", raising=False)
    child = REPO_ROOT / "results" / "full_gpu" / "_should_never_be_created_"
    assert not child.exists()
    with pytest.raises(PermissionError, match="protected historical"):
        assert_not_protected_historical_dir(child)
    assert not child.exists()


def test_cuda_probe_rejects_provider_change_during_execution() -> None:
    ort = MagicMock()
    cuda = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ort.get_available_providers.return_value = cuda
    session = ort.InferenceSession.return_value
    session.get_providers.side_effect = [cuda, ["CPUExecutionProvider"]]
    session.run.return_value = [[[1.0, 0.0, 3.5, 0.0]]]
    with patch.dict(sys.modules, {"onnxruntime": ort}):
        ok, _, details = probe_onnxruntime_cuda()
    assert not ok
    assert details["active_providers"] == ["CPUExecutionProvider"]
    session.disable_fallback.assert_called_once_with()
    ort.SessionOptions.return_value.add_session_config_entry.assert_called_once_with(
        "session.disable_cpu_ep_fallback", "1"
    )


def test_smoke_checks_each_measurement_even_with_valid_suite_metadata(tmp_path: Path) -> None:
    import verify_smoke_outputs

    record = {
        "device": "cuda:0",
        "model": "mobilenet_v3_large",
        "status": "ok",
        "latency_ms_mean": 2.0,
        "throughput_mean_ips": 500.0,
        "num_trials": 3,
        "raw_trial_means_ms": [2.0] * 3,
        "raw_trial_ips": [500.0] * 3,
    }
    path = tmp_path / "exp_a_batch_scaling.json"

    def errors(second: dict) -> list[str]:
        payload = {
            "device": "cuda",
            "records": [record, second],
            "provenance_ref": {"run_id": "one", "deployment_context": {}},
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return verify_smoke_outputs._verify_experiment_json(
            "exp_a_batch_scaling", path, expected_device="cuda", expected_model="mobilenet_v3_large",
            expected_min_trials=3, require_build_metadata=False,
        )[0]

    assert not errors(record)
    assert errors({**record, "device": "cpu"})
    assert errors({**record, "num_trials": 4})
    assert errors({**record, "raw_trial_ips": [500.0] * 4})
    for key in ("device", "model", "raw_trial_means_ms", "raw_trial_ips"):
        assert errors({k: v for k, v in record.items() if k != key})
