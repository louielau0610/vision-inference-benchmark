# Evidence-linked benchmark diagnostics

Use `diagnose` to investigate recorded runs without loading models or running a GPU benchmark. The default renderer uses deterministic Python rules and makes no network calls.

## Generate a report

From the repository root, after installing the CLI, run

```bash
vision-bench diagnose \
  --input results/full_gpu results/baseline_stability \
          results/baseline_stability_g6 results/linux_docker_validation \
  --json-out outputs/diagnosis.json \
  --markdown-out outputs/diagnosis.md
```

Read the Markdown findings first. Follow a reference such as `[F001]` to the JSON fact registry for the run ID, source artifact, SHA-256 digest, field path, value and unit. Fact IDs are local to one report. Keep both exports separate and outside the input directories.

## Interpret the checks

- **File integrity** — The loader checks registered artifacts against the suite manifest before reading completed runs. It also accepts the DrosoNav `drosonav_cuda_bench_v1` schema for P1/P2. Check the origin of the manifest independently. File hashes alone cannot authenticate its publisher.
- **Finding quality** — Rules identify patterns worth investigating. A report marked `VERIFIED` can still contain a failed stability audit. For example, Experiment G lacks metadata for a full cross-session comparison, and G6 records a stability failure. Compare Experiment H against eager BF16 to keep precision fixed and account for first-pass compilation separately.
- **Citation checks** — The verifier checks recognized measurements against facts cited on the same line, allowing rounding and selected unit conversions. It skips structural identifiers and some small counts. It cannot verify prose meaning, establish causality, or reliably associate multiple metrics on the same line. Review conclusions against the underlying data.
- **Failure handling** — Invalid manifests and failed narrative checks normally return exit code 2. Use `--allow-unverified` only to inspect recoverable input problems locally. Reports based on invalid evidence are marked unverified. This option does not bypass path restrictions or narrative checks.

## Regression coverage

Run `python -m pytest -q tests/test_diagnose_eval_harness.py` to exercise the 20-case evaluation harness and CLI regression tests. Coverage includes the four archived suites, synthetic examples, altered files, incorrect measurements and invalid references. Passing these cases only measures behavior on those fixtures.

The Python API also accepts a caller-supplied renderer. Treat it as trusted code with access to the supplied evidence. Only the default CLI path is guaranteed to render locally.
