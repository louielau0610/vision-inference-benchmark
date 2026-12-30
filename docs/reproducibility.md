# Reproducibility & Artifact Integrity Guide

Every table, claim, and figure in this repository is traceable to immutable per-run provenance records and raw JSON/CSV artifacts stored under `results/`.

## 1. Quick End-to-End Walkthrough

### Step 1: Clone the repository

```bash
git clone https://github.com/louielau0610/vision-inference-benchmark.git
cd vision-inference-benchmark
```

### Step 2: Verify published artifacts (minimal stdlib-only install)

Artifact integrity validation depends strictly on the Python standard library — no PyTorch, CUDA, or scientific stack is required:

```bash
pip install --no-deps -e .
vision-bench provenance --input results/full_gpu
# Or directly via stdlib module:
python -m vision_bench.provenance --input results/full_gpu
```

Expected result on a clean checkout (Linux or Windows):
- `Provenance valid=True manifest=True verified=20/20`
- `7` experiment groups audited (`exp_a` through `exp_f2`)
- `0` checksum or size errors

### Step 3: Install full runtime dependencies

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

# GPU environment (adjust CUDA index URL to match your driver):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev,onnx-gpu]"

# CPU-only environment:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# pip install -e ".[dev,onnx]"

vision-bench doctor
```

### Step 4: Run a fast CPU smoke test (~1 minute)

```bash
vision-bench run --config configs/quickstart.yaml
vision-bench provenance --input results/quickstart
vision-bench report --input results/quickstart
```

### Step 5: Regenerate reports and figures from published raw JSONs

```bash
vision-bench report --input results/full_gpu --figures-dir results/full_gpu/figures
```

### Step 6: Run selected or full GPU experiments

Both `scripts/run_all_gpu.sh` (Linux/macOS Bash) and `scripts/run_all_gpu.ps1` (Windows PowerShell) orchestrate all nine stages (`doctor`, `data`, `abd`, `c`, `e`, `f`, `f2`, `provenance`, `report`) with fail-fast exit-code propagation, `--dry-run`, `--only`, and `--output-dir`:

```bash
# Preview exact commands without executing
bash scripts/run_all_gpu.sh --dry-run

# Run selected experiments into an isolated output directory (preserves results/full_gpu/)
bash scripts/run_all_gpu.sh --only doctor,e,f2,provenance,report --output-dir results/custom_gpu

# Windows PowerShell equivalent
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_all_gpu.ps1 -DryRun
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_all_gpu.ps1 -Only doctor,e,f2,provenance,report -OutputDir results/custom_gpu
```

---

## 2. Provenance Model & Canonical Serialization

| Concept | Definition |
|---|---|
| **Experiment Identity** | Logical benchmark slot (`exp_a_batch_scaling`, `exp_b_precision_reliability`, `exp_c_region_batching`, `exp_d_backend_comparison`, `exp_e_profiling`, `exp_f_adaptive_precision`, `exp_f2_region_workload`). Each slot updates independently in `suite_manifest.json`. |
| **Run ID** | Unique per-execution identifier (`<UTC>_<short>_<hex6>`, e.g. `20261229T151757Z_eprofiling_f1295b`, or `legacy_<experiment>` for pre-v2 migrated records). Isolated per-run snapshots live under `runs/<run_id>/`. |
| **Artifact Checksums & Sizes** | Every registered JSON/CSV artifact records exact byte length (`size_bytes`) and `sha256` digest in both `runs/<run_id>/provenance.json` and `suite_manifest.json`. Active per-run copies (`runs/<run_id>/<file>`) are verified to match top-level files byte-for-byte. |
| **Canonical Text Serialization** | All text outputs (JSON, CSV, Markdown reports, manifests, environment snapshots, resolved configs) are written through `vision_bench.io_utils` in **UTF-8 with explicit LF (`\n`) line endings**. Repository `.gitattributes` enforces `text eol=lf` on all text artifacts and `binary` on PNG/model/archive files so Windows and Linux checkouts yield identical bytes regardless of `core.autocrlf`. |
| **Historical Result Migration** | Pre-v2 results (Experiments A–D) were migrated into `suite_manifest.json` with unverified historical metadata explicitly tagged `legacy_unknown` (`provenance_origin: "migrated_legacy"`). Historical Windows CRLF bytes in `results/full_gpu/` were normalized to canonical LF via idempotent migration while preserving every JSON value, CSV cell, historical timestamp, `legacy_unknown` field, `git_dirty` flag, and superseded run record (`runs/legacy_exp_e_profiling/`) untouched, with pre-migration CRLF digests archived under `canonical_lf_migration`. |

---

## 3. Verification vs. Re-Running Experiments

- **Artifact Verification (`vision-bench provenance --input <dir>`)** is **strictly read-only**. It validates manifest consistency, active run references, file existence, exact byte sizes, SHA-256 digests, and top-level vs. per-run copy parity without modifying files or executing models.
- **Re-Running Experiments (`vision-bench run/regions/profile/adaptive/workload`)** executes models on local hardware, creates a new `runs/<new_run_id>/` directory, and promotes the new run into `suite_manifest.json` only if execution succeeds (failed runs never overwrite valid active slots).

---

## 4. Integrity Errors vs. Historical Warnings

`vision-bench provenance` and `vision-bench report` strictly separate **blocking integrity errors** from **informational historical warnings**:

- **Integrity Errors (block formal report generation by default; exit code `2`)**:
  - Missing active artifact or per-run copy
  - SHA-256 checksum mismatch (including single-byte edits or CRLF/LF corruption)
  - Recorded `size_bytes` mismatch
  - Inconsistent artifact mapping between `suite_manifest.json` and `runs/<run_id>/provenance.json`
  - Invalid active run reference (`run_id` / `experiment_name` mismatch or non-`completed` active status)
  - *Diagnostic override*: `vision-bench report --input <dir> --allow-unverified` forces generation of an explicitly stamped **`UNVERIFIED DIAGNOSTIC REPORT`** for debugging only.
- **Historical & Environmental Warnings (surfaced in audit output and `report.md`; do NOT invalidate verified artifacts)**:
  - `migrated_legacy`: pre-v2 artifact whose original Git SHA or overwritten timestamp is honestly labeled `legacy_unknown`.
  - `git_dirty`: experiment run executed while uncommitted files existed in the working tree.
  - `Interrupted run` / `Failed run` in `run_history`: historical failed/cancelled attempt preserved for traceability while the active slot points to a valid completed run.
  - Mixed devices, Git commits, or PyTorch versions across experiments in the same suite directory.
