# One-click start: Docker -> all services -> health checks -> open the UI, Grafana, API docs and Langfuse.
# Run it via start.bat in the project root (double-click), or:  powershell -ExecutionPolicy Bypass -File scripts\start.ps1
#   -NoBrowser     don't open browser tabs
#   -TimeoutMin N  how long to wait for the API to become healthy (first run builds the image: ~15 min)
param([switch]$NoBrowser, [int]$TimeoutMin = 25)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Step($m) { Write-Host ""; Write-Host "==> $m" -ForegroundColor Cyan }
function Ok($m) { Write-Host "    OK   $m" -ForegroundColor Green }
function Info($m) { Write-Host "         $m" -ForegroundColor Gray }
function Stop-WithError($m) { Write-Host "    FAIL $m" -ForegroundColor Red; exit 1 }
function Read-EnvValue($name, $default) {
    $line = Select-String -Path .env -Pattern "^$name=(.*)$" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($line -and $line.Matches[0].Groups[1].Value.Trim()) { return $line.Matches[0].Groups[1].Value.Trim() }
    return $default
}

Write-Host "LLM Observability RAG service - starting everything" -ForegroundColor White

Step "1/5 Configuration"
if (-not (Test-Path .env)) { Stop-WithError ".env not found. Copy .env.example to .env and fill in your keys (docs/HANDOVER.md, step 4)." }
foreach ($k in "GROQ_API_KEY", "API_KEYS", "QDRANT_API_KEY", "REDIS_PASSWORD", "GRAFANA_ADMIN_PASSWORD") {
    $v = Read-EnvValue $k ""
    if (-not $v -or $v -match '^(change-me|gsk_\.\.\.)$') { Stop-WithError "$k is not set in .env" }
}
Ok ".env found and the required keys are set (values not shown)"

Step "2/5 Docker"
docker info *> $null
if ($LASTEXITCODE -ne 0) {
    $install = (Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Docker Desktop" -ErrorAction SilentlyContinue).InstallLocation
    $exe = @((Join-Path "$install" "Docker Desktop.exe"), "C:\Program Files\Docker\Docker\Docker Desktop.exe") | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if (-not $exe) { Stop-WithError "Docker is not running and Docker Desktop was not found. Start Docker Desktop, then run this again." }
    Info "Docker Desktop is not running - starting it ($exe)"
    Start-Process $exe
    $deadline = (Get-Date).AddMinutes(4)
    do { Start-Sleep 5; docker info *> $null } while ($LASTEXITCODE -ne 0 -and (Get-Date) -lt $deadline)
    if ($LASTEXITCODE -ne 0) { Stop-WithError "Docker did not become ready within 4 minutes. Open Docker Desktop and check it." }
}
Ok "Docker is running"

Step "3/5 Services (docker compose up -d)"
if (-not (docker image ls -q llm-observability-api:latest)) { Info "First run: building the API image (CUDA PyTorch + models), about 15 minutes" }
docker compose up -d 2>&1 | ForEach-Object { Info "$_" }
if ($LASTEXITCODE -ne 0) { Stop-WithError "docker compose up failed (see the messages above)" }
Ok "containers started"

Step "4/5 Waiting until every service is healthy"
$services = "qdrant", "redis", "prometheus", "grafana", "api"
$deadline = (Get-Date).AddMinutes($TimeoutMin)
do {
    $states = foreach ($s in $services) {
        $h = docker inspect --format "{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}" "llm-observability-$s-1" 2>$null
        "$s=$h"
    }
    $pending = $states | Where-Object { $_ -notmatch '=healthy$' }
    if (-not $pending) { break }
    Write-Host ("         waiting: " + ($pending -join ", ")) -ForegroundColor DarkGray
    Start-Sleep 5
} while ((Get-Date) -lt $deadline)
if ($pending) {
    docker compose logs --tail 25 api
    Stop-WithError ("not healthy after $TimeoutMin min: " + ($pending -join ", "))
}
Ok ("all healthy: " + ($services -join ", "))

try { $ready = Invoke-RestMethod http://127.0.0.1:8000/ready -TimeoutSec 15 } catch { $ready = $null }
if ($ready) {
    foreach ($p in $ready.checks.PSObject.Properties) {
        $mark = if ($p.Value.ok) { "ok  " } else { "DOWN" }
        Info ("/ready  {0} {1}" -f $mark, $p.Name)
    }
}

Step "5/5 Open"
$grafanaUser = Read-EnvValue "GRAFANA_ADMIN_USER" "admin"
$langfuse = Read-EnvValue "LANGFUSE_BASE_URL" "https://cloud.langfuse.com"
$urls = [ordered]@{
    "Chat UI"                 = "http://127.0.0.1:8000/ui"
    "Grafana: RAG dashboard"  = "http://127.0.0.1:3000/d/rag-service"
    "API docs (try /v1/chat)" = "http://127.0.0.1:8000/docs"
    "Langfuse traces"         = $langfuse
    "Prometheus targets"      = "http://127.0.0.1:9090/targets"
    "Qdrant dashboard"        = "http://127.0.0.1:6333/dashboard"
}
foreach ($k in $urls.Keys) { Write-Host ("    {0,-24} {1}" -f $k, $urls[$k]) -ForegroundColor White }
Info "Grafana login: $grafanaUser / GRAFANA_ADMIN_PASSWORD from .env.  Qdrant dashboard: QDRANT_API_KEY from .env."
Info "Live demo in a terminal: demo.bat     Stop everything: stop.bat"
if (-not $NoBrowser) {
    foreach ($k in "Chat UI", "Grafana: RAG dashboard", "API docs (try /v1/chat)", "Langfuse traces") { Start-Process $urls[$k]; Start-Sleep -Milliseconds 400 }
}
Write-Host ""
Write-Host "The project is live." -ForegroundColor Green
