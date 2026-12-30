<#
.SYNOPSIS
Full GPU benchmark suite orchestrator (Experiments A-F2) with fail-fast,
dry-run, step selection, and output directory overrides.

.EXAMPLE
.\scripts\run_all_gpu.ps1 -DryRun
.\scripts\run_all_gpu.ps1 -Only doctor,provenance -OutputDir results/full_gpu
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [string[]]$Only = @(),
    [string]$OutputDir = "results/full_gpu",
    [string]$FiguresDir = "",
    [string]$DataDir = "data"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$AllSteps = @("doctor", "data", "abd", "c", "e", "f", "f2", "provenance", "report")

if ([string]::IsNullOrWhiteSpace($FiguresDir)) {
    if ($OutputDir -eq "results/full_gpu" -or $OutputDir -eq "results\full_gpu") {
        $FiguresDir = "assets"
    } else {
        $FiguresDir = Join-Path $OutputDir "figures"
    }
}

$SelectedSteps = @()
if ($Only.Count -eq 0) {
    $SelectedSteps = $AllSteps
} else {
    foreach ($entry in $Only) {
        foreach ($token in ($entry -split ",")) {
            $step = $token.Trim()
            if ([string]::IsNullOrWhiteSpace($step)) { continue }
            if ($AllSteps -notcontains $step) {
                [Console]::Error.WriteLine("ERROR: Unknown step '$step'. Valid steps: $($AllSteps -join ', ')")
                exit 2
            }
            $SelectedSteps += $step
        }
    }
}

function Test-ShouldRun {
    param([string]$StepName)
    return ($SelectedSteps -contains $StepName)
}

function Invoke-BenchStep {
    param(
        [string]$Label,
        [string[]]$Arguments
    )
    Write-Output "=== $Label ==="
    if ($DryRun) {
        $rendered = ($Arguments | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } }) -join " "
        Write-Output "[DRY-RUN] vision-bench $rendered"
        return
    }
    & vision-bench @Arguments
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        [Console]::Error.WriteLine("ERROR: Step '$Label' failed with exit code $code.")
        exit $code
    }
}

$env:PYTHONUTF8 = "1"

if (Test-ShouldRun "doctor") {
    Invoke-BenchStep -Label "1. Environment Diagnostics" -Arguments @(
        "doctor", "--json-out", (Join-Path $OutputDir "environment.json")
    )
}

if (Test-ShouldRun "data") {
    Invoke-BenchStep -Label "2a. Prepare Imagenette2-320 Validation Set" -Arguments @(
        "data", "--dataset", "imagenette", "--data-dir", $DataDir
    )
    Invoke-BenchStep -Label "2b. Prepare COCO 2017 Multi-Region Validation Subset (min_boxes=4, 50 images)" -Arguments @(
        "data", "--dataset", "coco_regions", "--data-dir", $DataDir, "--max-images", "50", "--min-boxes", "4"
    )
    Invoke-BenchStep -Label "2c. Prepare COCO 2017 Dense Subset for Experiment C (min_boxes=8, 16 images)" -Arguments @(
        "data", "--dataset", "coco_regions", "--data-dir", $DataDir, "--max-images", "16", "--min-boxes", "8"
    )
}

if (Test-ShouldRun "abd") {
    Invoke-BenchStep -Label "3. Run Experiments A, B, and D (Scaling, Precision Reliability, Backends)" -Arguments @(
        "run", "--config", "configs/full_gpu.yaml", "--output-dir", $OutputDir, "--data-dir", $DataDir
    )
}

if (Test-ShouldRun "c") {
    Invoke-BenchStep -Label "4. Run Experiment C (Region-Level Batched Inference)" -Arguments @(
        "regions", "--config", "configs/regions.yaml", "--output-dir", $OutputDir, "--data-dir", $DataDir
    )
}

if (Test-ShouldRun "e") {
    Invoke-BenchStep -Label "5. Run Experiment E (Profiling & 2x2 Controlled Ablation)" -Arguments @(
        "profile", "--config", "configs/profiling.yaml", "--output-dir", $OutputDir, "--data-dir", $DataDir
    )
}

if (Test-ShouldRun "f") {
    Invoke-BenchStep -Label "6. Run Experiment F (Confidence-Aware Adaptive Precision Inference)" -Arguments @(
        "adaptive", "--config", "configs/adaptive.yaml", "--output-dir", $OutputDir, "--data-dir", $DataDir
    )
}

if (Test-ShouldRun "f2") {
    Invoke-BenchStep -Label "7. Run Experiment F2 (Shared-Image + Batched Focal-Crop Region Workload)" -Arguments @(
        "workload", "--config", "configs/region_workload.yaml", "--output-dir", $OutputDir, "--data-dir", $DataDir
    )
}

if (Test-ShouldRun "provenance") {
    Invoke-BenchStep -Label "8. Validate Artifact Integrity & Provenance" -Arguments @(
        "provenance", "--input", $OutputDir
    )
}

if (Test-ShouldRun "report") {
    Invoke-BenchStep -Label "9. Generate Publication Figures & Markdown Report" -Arguments @(
        "report", "--input", $OutputDir, "--figures-dir", $FiguresDir
    )
}
