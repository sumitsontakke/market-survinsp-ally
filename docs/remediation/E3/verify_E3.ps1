# Workstream E3 - verify benign-only FPR pilot outputs.

$ErrorActionPreference = "Stop"

$reportDir = "outputs\remediation\E3"
$manifest = Join-Path $reportDir "e3_benign_cohort_manifest.json"
$json = Join-Path $reportDir "e3_fpr_report.json"
$md = Join-Path $reportDir "e3_fpr_report.md"
$fail = 0

foreach ($path in @($manifest, $json, $md)) {
    if (-not (Test-Path $path)) {
        Write-Host "[FAIL] missing $path" -ForegroundColor Red
        $fail++
    } else {
        Write-Host "[OK]  $path" -ForegroundColor Green
    }
}

if (Test-Path $json) {
    $obj = Get-Content $json -Raw | ConvertFrom-Json
    if (-not $obj.reports.v1 -or -not $obj.reports.v4) {
        Write-Host "[FAIL] expected v1 and v4 reports" -ForegroundColor Red
        $fail++
    }
    $v1Locked = $obj.reports.v1.threshold_policies.locked_cv_threshold
    if ($null -eq $v1Locked.fpr_ci95_low -or $null -eq $v1Locked.fpr_ci95_high) {
        Write-Host "[FAIL] missing FPR confidence interval fields" -ForegroundColor Red
        $fail++
    } else {
        Write-Host "[OK]  FPR confidence interval fields present" -ForegroundColor Green
    }
    $minRuns = 5
    if ($obj.manifest.cohort_type -eq "pre_registered_e3_benign_final") {
        $minRuns = 50
    }
    if ([int]$obj.manifest.n_runs -lt $minRuns) {
        Write-Host "[FAIL] too few benign runs: $($obj.manifest.n_runs)" -ForegroundColor Red
        $fail++
    } else {
        Write-Host "[OK]  benign runs: $($obj.manifest.n_runs)" -ForegroundColor Green
    }
}

if ($fail -eq 0) {
    Write-Host ""
    Write-Host "PASS - Workstream E3 benign-FPR outputs verified." -ForegroundColor Green
    exit 0
}

Write-Host ""
Write-Host "FAIL - Workstream E3 verification found $fail issue(s)." -ForegroundColor Red
exit 1
