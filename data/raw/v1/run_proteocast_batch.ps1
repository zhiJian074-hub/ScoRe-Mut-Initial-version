# ============================================================================
# run_proteocast_batch.ps1  (ASCII-only version, avoids PowerShell 5.1
# encoding/BOM parsing issues with non-ASCII comment characters)
# ----------------------------------------------------------------------------
# Batch-calls the official ProteoCast Docker image (UniProt mode) to fetch
# MSA (and optional AlphaFoldDB structure) for every protein listed in a
# uniprot list file.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File run_proteocast_batch.ps1 `
#       -UniprotList "uniprot_list.txt" `
#       -JobsRoot "proteocast_jobs"
#
# Prerequisites:
#   1. You have already tested at least 1 protein manually (with -v mount)
#      and confirmed the real MSA filename pattern. Adjust -ExpectedMsaGlob
#      below if it differs from "AF-*-msa_v*.a3m".
#   2. Docker Desktop can already pull/run marinaabakarova/proteocast.
# ============================================================================

param(
    [Parameter(Mandatory=$true)]
    [string]$UniprotList,

    [Parameter(Mandatory=$true)]
    [string]$JobsRoot,

    [string]$DockerImage = "marinaabakarova/proteocast:latest",
    [string]$Chain = "A",
    [string]$ExpectedMsaGlob = "AF-*-msa_v*.a3m"
)

if (-not (Test-Path $UniprotList)) {
    Write-Host "[ERROR] uniprot list file not found: $UniprotList" -ForegroundColor Red
    exit 1
}

New-Item -ItemType Directory -Force -Path $JobsRoot | Out-Null

$SuccessListPath = Join-Path $JobsRoot "success_list.txt"
$FailedListPath  = Join-Path $JobsRoot "failed_list.txt"
"" | Out-File -FilePath $SuccessListPath -Encoding utf8
"" | Out-File -FilePath $FailedListPath -Encoding utf8

$uniprotIds = Get-Content $UniprotList | Where-Object { $_.Trim() -ne "" }
$total = $uniprotIds.Count
$counter = 0

foreach ($uniprotId in $uniprotIds) {
    $uniprotId = $uniprotId.Trim()
    $counter++

    $jobDir = Join-Path $JobsRoot $uniprotId
    New-Item -ItemType Directory -Force -Path $jobDir | Out-Null

    Write-Host "[$counter/$total] processing: $uniprotId" -ForegroundColor Cyan

    $dockerVolumePath = $jobDir
    $logFile = Join-Path $jobDir "proteocast.log"

    $dockerArgs = @(
        "run", "--rm",
        "-v", "${dockerVolumePath}:/opt/job",
        $DockerImage,
        "/bin/bash", "-c", "cd / && bash run.sh $uniprotId $Chain $uniprotId"
    )

    try {
        & docker @dockerArgs *> $logFile
        $exitCode = $LASTEXITCODE
    } catch {
        $exitCode = 1
        $_.Exception.Message | Out-File -Append $logFile
    }

    $msaFiles = Get-ChildItem -Path $jobDir -Filter $ExpectedMsaGlob -ErrorAction SilentlyContinue

    if ($exitCode -eq 0 -and $msaFiles.Count -gt 0) {
        Add-Content -Path $SuccessListPath -Value $uniprotId
        Write-Host "  [OK] $uniprotId -> $($msaFiles[0].Name)" -ForegroundColor Green
    } else {
        Add-Content -Path $FailedListPath -Value $uniprotId
        Write-Host "  [FAIL] $uniprotId (see $logFile)" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "All done." -ForegroundColor Cyan
$successCount = (Get-Content $SuccessListPath | Where-Object { $_.Trim() -ne "" }).Count
$failedCount  = (Get-Content $FailedListPath  | Where-Object { $_.Trim() -ne "" }).Count
Write-Host "Success: $successCount -> $SuccessListPath"
Write-Host "Failed:  $failedCount -> $FailedListPath"
