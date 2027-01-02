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
vision-bench provenance --input results/baseline_stability
vision-bench provenance --input results/baseline_stability_g6
# Or directly via stdlib module:
python -m vision_bench.provenance --input results/full_gpu
```

Expected results on a clean checkout (Linux or Windows):
- `results/full_gpu`: `Provenance valid=True manifest=True verified=20/20` (`7` experiment groups)
- `results/baseline_stability`: `Provenance valid=True manifest=True verified=9/9` (`exp_g_baseline_stability`)
- `results/baseline_stability_g6`: `Provenance valid=True manifest=True verified=8/8` (`exp_g6_isolated_residency`)
- `0` checksum or size errors

### Step 3: Install full runtime dependencies (or use Docker)

For reproducible containerized execution on Linux, see [docs/deployment.md](docs/deployment.md) (`make docker-quickstart` / `make docker-smoke-gpu`). For native Python installs using pinned constraints:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

# GPU environment (CUDA 12.6 — never mix onnxruntime and onnxruntime-gpu):
pip install --extra-index-url https://download.pytorch.org/whl/cu126 -c constraints/cuda.txt -e ".[dev,onnx-gpu,telemetry]"

# CPU-only environment:
# pip install --extra-index-url https://download.pytorch.org/whl/cpu -c constraints/cpu.txt -e ".[dev,onnx]"

python scripts/check_env_consistency.py --variant auto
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

# Run selected experiments into an isolated output & data directory (preserves results/full_gpu/)
bash scripts/run_all_gpu.sh --only doctor,e,f2,provenance,report --output-dir results/custom_gpu --data-dir data

# Windows PowerShell equivalent
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_all_gpu.ps1 -DryRun
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_all_gpu.ps1 -Only doctor,e,f2,provenance,report -OutputDir results/custom_gpu -DataDir data
```

---

## 2. Provenance Model & Canonical Serialization

| Concept | Definition |
|---|---|
| **Experiment Identity** | Logical benchmark slot (`exp_a_batch_scaling`, `exp_b_precision_reliability`, `exp_c_region_batching`, `exp_d_backend_comparison`, `exp_e_profiling`, `exp_f_adaptive_precision`, `exp_f2_region_workload`). Each slot updates independently in `suite_manifest.json`. |
| **Run ID** | Unique per-execution identifier (`<UTC>_<short>_<hex6>`, e.g. `20261229T151757Z_eprofiling_f1295b`, or `legacy_<experiment>` for pre-v2 migrated records). Isolated per-run snapshots live under `runs/<run_id>/`. |
| **Artifact Checksums & Sizes** | Every registered JSON/CSV artifact records exact byte length (`size_bytes`) and `sha256` digest in both `runs/<run_id>/provenance.json` and `suite_manifest.json`. Active per-run copies (`runs/<run_id>/<file>`) are verified to match top-level files byte-for-byte. |
| **Canonical Text Serialization** | All text outputs (JSON, CSV, Markdown reports, manifests, environment snapshots, resolved configs) are written through `vision_bench.io_utils` in **UTF-8 with explicit LF (`\n`) line endings**. Repository `.gitattributes` enforces `text eol=lf` on all text artifacts and `binary` on PNG/model/archive files so Windows and Linux checkouts yield identical bytes regardless of `core.autocrlf`. |
| **Cache-Independent COCO Sampling** | Raw COCO 2017 annotations (`instances_val2017.json`) and downloaded images (`images/`) are decoupled from experiment sample selection. New runs use deterministic protocol `coco_val2017_deterministic_v2` (computed directly from annotations, `seed`, `min_boxes_per_image`, and `max_boxes_per_image` with a v2 fingerprint over ordered image IDs and box coordinates) rather than inheriting prior cache prefixes. The exact historical 50-image / 505-region Experiment F2 sample list (`b6c0fc46eada2944`) is preserved as a public frozen manifest at `configs/manifests/coco_val2017_f2_historical_50images.json`. |
| **Container Build vs. Runtime Provenance** | New container runs record cleanly separated `deployment_context.build_metadata` (`image_tag`, `image_variant`, `base_image`, `constraints_file`, `constraints_sha256`, `build_date_utc`, `source_git_commit`, `source_git_dirty`) baked into `/etc/vision-bench/build-metadata.json` at image build time (without copying `.git`) alongside `deployment_context.runtime_metadata` (`in_container`, `uid`, `gid`, `requested_device`, `effective_device`, `requested_backends`, `effective_backends`, `resolved_packages`). Missing container fields are recorded as `unavailable`/`null` and never fabricated; historical `schema_version = "2.0"` artifacts without `deployment_context` remain fully compatible. |
| **Historical Result Migration** | Pre-v2 results (Experiments A–D) were migrated into `suite_manifest.json` with unverified historical metadata explicitly tagged `legacy_unknown` (`provenance_origin: "migrated_legacy"`). Historical Windows CRLF bytes in `results/full_gpu/` were normalized to canonical LF via two-phase preflight-then-commit migration while preserving every JSON value, CSV cell, historical timestamp, `legacy_unknown` field, `git_dirty` flag, and superseded run record (`runs/legacy_exp_e_profiling/`) untouched, with pre-migration CRLF digests archived under `canonical_lf_migration`. |

---

## 3. Verification vs. Re-Running Experiments

- **Artifact Verification (`vision-bench provenance --input <dir>`)** is **strictly read-only**. It validates manifest consistency, active run references, file existence, exact byte sizes, SHA-256 digests, and top-level vs. per-run copy parity without modifying files or executing models.
- **Re-Running Experiments (`vision-bench run/regions/profile/adaptive/workload`)** executes models on local hardware, creates a new `runs/<new_run_id>/` directory, and promotes the new run into `suite_manifest.json` only if execution succeeds (failed runs never overwrite valid active slots).

---

## 4. Integrity Errors vs. Historical Warnings

`vision-bench provenance` and `vision-bench report` strictly separate **blocking integrity errors** from **informational historical warnings**:

- **Integrity Errors (block formal report generation by default; exit code `2`)**:
  - Missing or corrupted `suite_manifest.json` / `provenance.json`, unsupported `schema_version`, or empty `experiments`
  - Missing active artifact or missing required native per-run copy (`runs/<run_id>/<file>`)
  - SHA-256 checksum mismatch (including single-byte edits or CRLF/LF corruption) or missing/invalid SHA-256 format
  - Recorded `size_bytes` mismatch or missing/invalid `size_bytes`
  - Inconsistent 5-field artifact mapping (`role`, `relative_path`, `run_relative_path`, `size_bytes`, `sha256`) between `suite_manifest.json` and `runs/<run_id>/provenance.json`, duplicate paths, or `primary_artifact` not pointing to a registered `raw_json`
  - Invalid active run reference (`run_id` / `experiment_name` mismatch or non-`completed` status in either manifest or provenance)
  - *Formal report isolation*: Formal reports (`report.md`) read **strictly** from verified, active, `completed` `primary_artifact` entries in `suite_manifest.json` and never silently ingest unregistered or orphan directory JSONs.
  - *Diagnostic override*: `vision-bench report --input <dir> --allow-unverified` writes to **`report_unverified.md`** and an isolated **`figures_unverified/`** subdirectory (even when `--figures-dir` is explicitly provided) stamped with an **`UNVERIFIED DIAGNOSTIC REPORT`** banner so verified formal reports, SVGs, and PNGs are never overwritten.
- **Historical & Environmental Warnings (surfaced in audit output and `report.md`; do NOT invalidate verified artifacts)**:
  - `migrated_legacy`: pre-v2 artifact whose original Git SHA or overwritten timestamp is honestly labeled `legacy_unknown`.
  - `git_dirty`: experiment run executed while uncommitted files existed in the working tree.
  - `Interrupted run` / `Failed run` in `run_history`: historical failed/cancelled attempt preserved for traceability while the active slot points to a valid completed run.
  - Mixed devices, Git commits, or PyTorch versions across experiments in the same suite directory.
