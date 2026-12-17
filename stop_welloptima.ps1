$Root = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $Root ".welloptima_pids.json"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  WELLOPTIMA AI - Stopping Launcher-Managed Servers" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

if (-not (Test-Path $PidFile)) {
    Write-Host "[INFO] No active WELLOPTIMA AI PID tracking file found." -ForegroundColor Yellow
    exit 0
}

$data = Get-Content $PidFile -Raw | ConvertFrom-Json
$stoppedAny = $false
foreach ($key in @("backend_pid", "frontend_pid")) {
    $procId = $data.$key
    if ($procId) {
        $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
        if ($proc) {
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
            Write-Host "[STOPPED] $key (PID $procId)" -ForegroundColor Green
            $stoppedAny = $true
        }
    }
}
Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
if (-not $stoppedAny) {
    Write-Host "[INFO] No launcher-started WELLOPTIMA AI processes were running." -ForegroundColor Yellow
}
