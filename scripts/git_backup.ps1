<#
.SYNOPSIS
    Auto-commit and push any changed Dojo source files to GitHub.

.DESCRIPTION
    Stages all tracked changes (respecting .gitignore), commits with a
    timestamp message, and pushes to origin/master.  Safe to run repeatedly —
    does nothing if there are no changes.

    Scheduled daily by the Dojo-GitBackup Task Scheduler task.

.NOTES
    Log file: %TEMP%\dojo_backup.log  (last 500 lines kept)
#>

$repoPath = "\\Syno44CDT\56AD\Noah\RL\abu experiments\Dojo"
$logFile  = "$env:TEMP\dojo_backup.log"
$maxLines = 500

function Write-Log {
    param([string]$Message, [string]$Level = "INFO")
    $ts   = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] [$Level] $Message"
    Write-Host $line
    Add-Content -Path $logFile -Value $line
}

# Trim log to last $maxLines lines
if (Test-Path $logFile) {
    $lines = Get-Content $logFile
    if ($lines.Count -gt $maxLines) {
        $lines | Select-Object -Last $maxLines | Set-Content $logFile
    }
}

Write-Log "--- Dojo backup started ---"

# Verify repo path is reachable
if (-not (Test-Path $repoPath)) {
    Write-Log "Repo path not reachable: $repoPath" "ERROR"
    exit 1
}

Set-Location $repoPath

# Trust the NAS path (needed because owner SID differs from current user)
git config --global --add safe.directory "%(prefix)///syno44cdt/56AD/Noah/RL/abu experiments/Dojo" 2>$null

# Check for changes
$status = git status --porcelain 2>&1
if (-not $status) {
    Write-Log "No changes — nothing to commit."
    Write-Log "--- Done ---"
    exit 0
}

Write-Log "Changes detected:`n$status"

# Stage everything (outputs/, .venv/, .claude/ excluded by .gitignore)
git add . 2>&1 | ForEach-Object { Write-Log $_ }

# Commit
$timestamp   = Get-Date -Format "yyyy-MM-dd HH:mm"
$commitMsg   = "Auto-backup: $timestamp"
$commitResult = git commit -m $commitMsg 2>&1
Write-Log "Commit: $commitResult"

if ($LASTEXITCODE -ne 0) {
    Write-Log "Commit failed (exit $LASTEXITCODE)" "ERROR"
    exit 1
}

# Push
$pushResult = git push origin master 2>&1
Write-Log "Push: $pushResult"

if ($LASTEXITCODE -ne 0) {
    Write-Log "Push failed (exit $LASTEXITCODE) — will retry next run." "WARN"
    exit 1
}

Write-Log "Backup successful."
Write-Log "--- Done ---"
exit 0
