# Stop every service. Data (index, Redis, Grafana, Prometheus) stays in Docker volumes; start.bat brings it all back.
#   -Down   also remove the containers (volumes are still kept)
param([switch]$Down)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if ($Down) { docker compose down } else { docker compose stop }
Write-Host ""
Write-Host "Stopped. Your data is kept; run start.bat to bring everything back." -ForegroundColor Green
