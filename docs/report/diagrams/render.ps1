# Render docs/report/diagrams/svg/*.svg to png/*.png (2x) with headless Microsoft Edge.
#   powershell -File docs/report/diagrams/render.ps1
$ErrorActionPreference = "Continue"  # Edge prints "N bytes written" on stderr; PowerShell 5.1 would treat it as an error
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$edge = @("C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "C:\Program Files\Microsoft\Edge\Application\msedge.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
$png = Join-Path $here "png"
New-Item -ItemType Directory -Force $png | Out-Null
$profile = Join-Path $env:TEMP "edge-render-profile"
foreach ($svg in Get-ChildItem (Join-Path $here "svg") -Filter *.svg) {
    $text = [IO.File]::ReadAllText($svg.FullName)
    $w = [int]([regex]::Match($text, 'width="(\d+)"').Groups[1].Value)
    $h = [int]([regex]::Match($text, 'height="(\d+)"').Groups[1].Value)
    $html = Join-Path $env:TEMP "$($svg.BaseName).html"
    [IO.File]::WriteAllText($html, "<html><body style='margin:0;background:#fff'>$text</body></html>", (New-Object Text.UTF8Encoding($false)))
    $out = Join-Path $png "$($svg.BaseName).png"
    & $edge --headless=new --disable-gpu --hide-scrollbars --user-data-dir="$profile" --force-device-scale-factor=2 `
        --window-size="$w,$h" --screenshot="$out" "file:///$($html -replace '\\','/')" 2>$null | Out-Null
    Start-Sleep -Milliseconds 300
    Write-Output ("{0} {1}x{2}" -f $svg.BaseName, $w, $h)
}
