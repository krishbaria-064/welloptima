param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $Root "backend"
$FrontendDir = Join-Path $Root "frontend"
$LogsDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$PidFile = Join-Path $Root ".welloptima_pids.json"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  WELLOPTIMA AI - Independent One-Click Launcher" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Check dependencies
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Python executable not found in PATH." -ForegroundColor Red
    exit 1
}
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Node.js executable not found in PATH." -ForegroundColor Red
    exit 1
}
$ViteBin = Join-Path $FrontendDir "node_modules\vite\bin\vite.js"
if (-not (Test-Path $ViteBin)) {
    Write-Host "[ERROR] Frontend dependencies missing (run 'npm install' in frontend)." -ForegroundColor Red
    exit 1
}

function Test-UrlOk {
    param([string]$Url)
    try {
        $r = Invoke-WebRequest -Uri $Url -TimeoutSec 2 -UseBasicParsing
        return ($r.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Test-PortInUse {
    param([int]$Port)
    return ($null -ne (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1))
}

$StartedBackendPid = $null
$StartedFrontendPid = $null
if (Test-Path $PidFile) {
    try {
        $prev = Get-Content $PidFile -Raw | ConvertFrom-Json
        if ($prev.backend_pid -and (Get-Process -Id $prev.backend_pid -ErrorAction SilentlyContinue)) { $StartedBackendPid = $prev.backend_pid }
        if ($prev.frontend_pid -and (Get-Process -Id $prev.frontend_pid -ErrorAction SilentlyContinue)) { $StartedFrontendPid = $prev.frontend_pid }
    } catch {}
}

# 1. Backend check/start on 8050
$BackendHealthUrl = "http://127.0.0.1:8050/api/v1/health"
$BackendReady = $false
if (Test-UrlOk $BackendHealthUrl) {
    try {
        $h = (Invoke-WebRequest -Uri $BackendHealthUrl -TimeoutSec 2 -UseBasicParsing).Content | ConvertFrom-Json
        if ($h.app -eq "WELLOPTIMA AI") {
            Write-Host "[OK] Backend already healthy on http://127.0.0.1:8050" -ForegroundColor Green
            $BackendReady = $true
        }
    } catch {}
}

if (-not $BackendReady) {
    if (Test-PortInUse 8050) {
        Write-Host "[ERROR] Port 8050 is occupied by another service." -ForegroundColor Red
        exit 1
    }
    Write-Host "[START] Starting WELLOPTIMA AI FastAPI backend on port 8050..." -ForegroundColor Yellow
    $p = Start-Process -FilePath "python" -ArgumentList "-m","uvicorn","app.main:app","--host","127.0.0.1","--port","8050" -WorkingDirectory $BackendDir -WindowStyle Hidden -RedirectStandardOutput (Join-Path $LogsDir "backend.out.log") -RedirectStandardError (Join-Path $LogsDir "backend.err.log") -PassThru
    $StartedBackendPid = $p.Id
    for ($i = 0; $i -lt 30; $i++) {
        if (Test-UrlOk $BackendHealthUrl) { $BackendReady = $true; break }
        Start-Sleep -Milliseconds 500
    }
    if (-not $BackendReady) {
        Write-Host "[ERROR] Backend failed to start within 15s." -ForegroundColor Red
        exit 1
    }
    Write-Host "[OK] Backend healthy on http://127.0.0.1:8050 (PID $StartedBackendPid)" -ForegroundColor Green
}

# 2. Frontend check/start on 5185 (fallback 5186+)
$FrontendPort = 5185
$FrontendReady = $false

for ($cand = 5185; $cand -le 5195; $cand++) {
    $probeUrl = "http://127.0.0.1:$cand"
    if (Test-UrlOk $probeUrl) {
        try {
            $html = (Invoke-WebRequest -Uri $probeUrl -TimeoutSec 2 -UseBasicParsing).Content
            if ($html -match "WELLOPTIMA AI") {
                $FrontendPort = $cand
                $FrontendReady = $true
                Write-Host "[OK] Frontend already running on http://localhost:$cand" -ForegroundColor Green
                break
            }
        } catch {}
    } elseif (-not (Test-PortInUse $cand)) {
        $FrontendPort = $cand
        break
    }
}

if (-not $FrontendReady) {
    Write-Host "[START] Starting WELLOPTIMA AI Vite frontend on port $FrontendPort..." -ForegroundColor Yellow
    $p = Start-Process -FilePath "node" -ArgumentList $ViteBin,"--host","0.0.0.0","--port","$FrontendPort","--strictPort" -WorkingDirectory $FrontendDir -WindowStyle Hidden -RedirectStandardOutput (Join-Path $LogsDir "frontend.out.log") -RedirectStandardError (Join-Path $LogsDir "frontend.err.log") -PassThru
    $StartedFrontendPid = $p.Id
    $ProbeUrl = "http://127.0.0.1:$FrontendPort"
    for ($i = 0; $i -lt 30; $i++) {
        if (Test-UrlOk $ProbeUrl) { $FrontendReady = $true; break }
        Start-Sleep -Milliseconds 500
    }
    if (-not $FrontendReady) {
        Write-Host "[ERROR] Frontend failed to start on port $FrontendPort." -ForegroundColor Red
        exit 1
    }
    Write-Host "[OK] Frontend ready at http://localhost:$FrontendPort (PID $StartedFrontendPid)" -ForegroundColor Green
}

@{
    backend_pid = $StartedBackendPid
    frontend_pid = $StartedFrontendPid
    frontend_url = "http://localhost:$FrontendPort"
} | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

$FinalUrl = "http://localhost:$FrontendPort"
Write-Host ""
Write-Host "WELLOPTIMA AI Ready: $FinalUrl" -ForegroundColor Cyan
if (-not $NoBrowser) {
    Start-Process $FinalUrl
}
