"""Stdlib-only execution-level command routing & fail-fast tests for run_all_gpu.{sh,ps1}."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_stub_unix(bin_dir: Path, log_file: Path, fail_on_cmd: str = "") -> None:
    stub = bin_dir / "vision-bench"
    py = sys.executable
    stub.write_text(
        f"""#!/usr/bin/env bash
"{py}" -c '
import json, sys
log_p, fail_cmd, *argv = sys.argv[1:]
with open(log_p, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")
if fail_cmd and argv and argv[0] == fail_cmd:
    sys.exit(42)
' "{log_file}" "{fail_on_cmd}" "$@"
""",
        encoding="utf-8",
        newline="\n",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _make_stub_windows(bin_dir: Path, log_file: Path, fail_on_cmd: str = "") -> None:
    # Helper python script invoked by vision-bench.cmd so spaces in arguments survive cleanly
    helper = bin_dir / "_stub_logger.py"
    helper.write_text(
        """import json, sys
log_p, fail_cmd, *argv = sys.argv[1:]
with open(log_p, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")
if fail_cmd and argv and argv[0] == fail_cmd:
    sys.exit(42)
""",
        encoding="utf-8",
        newline="\n",
    )
    cmd = bin_dir / "vision-bench.cmd"
    cmd.write_text(
        f'@echo off\r\n"{sys.executable}" "{helper}" "{log_file}" "{fail_on_cmd}" %*\r\n',
        encoding="utf-8",
    )


@pytest.mark.skipif(sys.platform == "win32", reason="Bash routing test executes natively on Unix/Linux")
def test_bash_gpu_script_routing_data_dir_propagation_and_fail_fast(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_file = tmp_path / "calls.jsonl"
    _make_stub_unix(bin_dir, log_file)

    out_dir = tmp_path / "out with spaces"
    data_dir = tmp_path / "data with spaces"
    figs_dir = tmp_path / "figs with spaces"
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"

    # 1. Full execution routed to stub
    proc = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "run_all_gpu.sh"),
            "--output-dir",
            str(out_dir),
            "--data-dir",
            str(data_dir),
            "--figures-dir",
            str(figs_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    subcmds = [c[0] for c in calls]
    assert subcmds == [
        "doctor",
        "data",
        "data",
        "data",
        "run",
        "regions",
        "profile",
        "adaptive",
        "workload",
        "provenance",
        "report",
    ]
    # Verify --data-dir, --output-dir, and --figures-dir (with spaces!) propagated cleanly
    for call in calls:
        if call[0] in {"run", "regions", "profile", "adaptive", "workload"}:
            assert "--data-dir" in call and call[call.index("--data-dir") + 1] == str(data_dir)
            assert "--output-dir" in call and call[call.index("--output-dir") + 1] == str(out_dir)
        elif call[0] == "report":
            assert "--figures-dir" in call and call[call.index("--figures-dir") + 1] == str(figs_dir)

    # 2. Fail-fast test: stub fails on 'profile' -> 'adaptive', 'workload', 'provenance', 'report' MUST NOT run!
    log_fail = tmp_path / "calls_fail.jsonl"
    _make_stub_unix(bin_dir, log_fail, fail_on_cmd="profile")
    proc_fail = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "run_all_gpu.sh"),
            "--output-dir",
            str(out_dir),
            "--data-dir",
            str(data_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail.returncode == 42
    fail_cmds = [json.loads(line)[0] for line in log_fail.read_text(encoding="utf-8").splitlines()]
    assert "profile" in fail_cmds
    assert not any(c in fail_cmds for c in ("adaptive", "workload", "provenance", "report"))


@pytest.mark.skipif(
    sys.platform != "win32" or shutil.which("powershell") is None,
    reason="PowerShell routing test executes on Windows hosts with PowerShell",
)
def test_powershell_gpu_script_dry_run_routing_and_fail_fast(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_file = tmp_path / "calls.jsonl"
    _make_stub_windows(bin_dir, log_file)

    out_dir = tmp_path / "out with spaces"
    data_dir = tmp_path / "data with spaces"
    figs_dir = tmp_path / "figs with spaces"
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"

    # 1. Dry-run check (does not invoke stub)
    dry = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(REPO_ROOT / "scripts" / "run_all_gpu.ps1"),
            "-DryRun",
            "-OutputDir",
            str(out_dir),
            "-DataDir",
            str(data_dir),
            "-FiguresDir",
            str(figs_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "[DRY-RUN]" in dry.stdout
    assert "--data-dir" in dry.stdout
    assert "--figures-dir" in dry.stdout
    assert not log_file.exists()

    # 2. Live execution routed to stub
    proc = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(REPO_ROOT / "scripts" / "run_all_gpu.ps1"),
            "-OutputDir",
            str(out_dir),
            "-DataDir",
            str(data_dir),
            "-FiguresDir",
            str(figs_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    subcmds = [c[0] for c in calls]
    assert subcmds == [
        "doctor",
        "data",
        "data",
        "data",
        "run",
        "regions",
        "profile",
        "adaptive",
        "workload",
        "provenance",
        "report",
    ]
    for call in calls:
        if call[0] in {"run", "regions", "profile", "adaptive", "workload"}:
            assert "--data-dir" in call and call[call.index("--data-dir") + 1] == str(data_dir)
            assert "--output-dir" in call and call[call.index("--output-dir") + 1] == str(out_dir)
        elif call[0] == "report":
            assert "--figures-dir" in call and call[call.index("--figures-dir") + 1] == str(figs_dir)

    # 3. Fail-fast test: stub fails on 'profile' -> later steps MUST NOT run!
    log_fail = tmp_path / "calls_fail.jsonl"
    _make_stub_windows(bin_dir, log_fail, fail_on_cmd="profile")
    proc_fail = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(REPO_ROOT / "scripts" / "run_all_gpu.ps1"),
            "-OutputDir",
            str(out_dir),
            "-DataDir",
            str(data_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail.returncode == 42
    fail_cmds = [json.loads(line)[0] for line in log_fail.read_text(encoding="utf-8").splitlines()]
    assert "profile" in fail_cmds
    assert not any(c in fail_cmds for c in ("adaptive", "workload", "provenance", "report"))
