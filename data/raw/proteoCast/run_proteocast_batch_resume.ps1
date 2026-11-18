# ============================================================================
# run_proteocast_batch_resume.ps1  (ASCII-only, resume-after-interruption)
# ----------------------------------------------------------------------------
# Resumes a ProteoCast Docker batch run after an interruption (e.g. computer
# shutdown). Excludes proteins already recorded in success_list.txt, and
# retries everything else: proteins never attempted AND proteins previously
# recorded in failed_list.txt. Job output still goes into the same JobsRoot
# (proteocast_jobs), so retried proteins' job folders get overwritten with
# a fresh attempt. Results of THIS run are written to NEW tracking files
# (success_list2.txt / failed_list2.txt) so the original success_list.txt /
# failed_list.txt are left untouched as a record of the earlier run.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File run_proteocast_batch_resume.ps1 `
#       -UniprotList "uniprot_list.txt" `
#       -SuccessList "proteocast_jobs\success_list.txt" `
#       -FailedList  "proteocast_jobs\failed_list.txt" `
#       -JobsRoot    "proteocast_jobs"
# ============================================================================

param(
    [Parameter(Mandatory=$true)]
    [string]$UniprotList,

    [Parameter(Mandatory=$true)]
    [string]$SuccessList,

    [Parameter(Mandatory=$true)]
    [string]$FailedList,

    [Parameter(Mandatory=$true)]
    [string]$JobsRoot,

    [string]$DockerImage = "marinaabakarova/proteocast:latest",
    [string]$Chain = "A",
    [string]$ExpectedMsaGlob = "AF-*-msa_v*.a3m"
)

function Read-IdList {
    param([string]$Path)
    if (-not (Test-Path $Path)) {
        return @()
    }
    return Get-Content $Path | Where-Object { $_.Trim() -ne "" } | ForEach-Object { $_.Trim() }
}

if (-not (Test-Path $UniprotList)) {
    Write-Host "[ERROR] uniprot list file not found: $UniprotList" -ForegroundColor Red
    exit 1
}

New-Item -ItemType Directory -Force -Path $JobsRoot | Out-Null
$JobsRoot = (Resolve-Path $JobsRoot).Path
Write-Host "Resolved JobsRoot to absolute path: $JobsRoot" -ForegroundColor DarkGray

$allIds     = Read-IdList -Path $UniprotList
$successIds = Read-IdList -Path $SuccessList
$failedIds  = Read-IdList -Path $FailedList

# Only exclude already-succeeded proteins. Everything else (never attempted
# AND previously failed) will be retried in this run.
$remainingIds = $allIds | Where-Object { $successIds -notcontains $_ }
$neverAttemptedCount = ($remainingIds | Where-Object { $failedIds -notcontains $_ }).Count
$retryFailedCount    = ($remainingIds | Where-Object { $failedIds -contains $_ }).Count

Write-Host "Total in uniprot list      : $($allIds.Count)"
Write-Host "Already succeeded (skipped): $($successIds.Count)"
Write-Host "Never attempted (to run)   : $neverAttemptedCount"
Write-Host "Previously failed (retry)  : $retryFailedCount"
Write-Host "Total to process this run  : $($remainingIds.Count)"
Write-Host ""

if ($remainingIds.Count -eq 0) {
    Write-Host "Nothing left to process. All proteins already succeeded." -ForegroundColor Green
    exit 0
}

# New tracking files for THIS run's results (do not touch the original
# success_list.txt / failed_list.txt, which remain a record of prior runs).
$successListDir = Split-Path -Parent $SuccessList
$failedListDir  = Split-Path -Parent $FailedList
$SuccessList2 = Join-Path $successListDir "success_list2.txt"
$FailedList2  = Join-Path $failedListDir  "failed_list2.txt"
if (-not (Test-Path $SuccessList2)) { "" | Out-File -FilePath $SuccessList2 -Encoding utf8 }
if (-not (Test-Path $FailedList2))  { "" | Out-File -FilePath $FailedList2 -Encoding utf8 }

$total = $remainingIds.Count
$counter = 0

foreach ($uniprotId in $remainingIds) {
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
        Add-Content -Path $SuccessList2 -Value $uniprotId
        Write-Host "  [OK] $uniprotId -> $($msaFiles[0].Name)" -ForegroundColor Green
    } else {
        Add-Content -Path $FailedList2 -Value $uniprotId
        Write-Host "  [FAIL] $uniprotId (see $logFile)" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "All done." -ForegroundColor Cyan

$finalSuccessIds = Read-IdList -Path $SuccessList2 | Select-Object -Unique
$finalSuccessIds | Out-File -FilePath $SuccessList2 -Encoding utf8

$finalFailedIds = Read-IdList -Path $FailedList2 | Select-Object -Unique
$finalFailedIds = $finalFailedIds | Where-Object { $finalSuccessIds -notcontains $_ }
$finalFailedIds | Out-File -FilePath $FailedList2 -Encoding utf8

Write-Host "This-run success: $($finalSuccessIds.Count) -> $SuccessList2"
Write-Host "This-run failed:  $($finalFailedIds.Count) -> $FailedList2"
Write-Host ""
Write-Host "NOTE: merge success_list.txt + success_list2.txt yourself afterward" -ForegroundColor DarkGray
Write-Host "      if you want a single combined record." -ForegroundColor DarkGray
