# Saved as UTF-8 with BOM: Windows PowerShell 5.1 reads BOM-less scripts as ANSI and breaks on non-ASCII.
# Rebuild every report artifact: diagrams (SVG -> PNG), PROJECT_REPORT.md, the .docx files, and their PDFs.
#   powershell -ExecutionPolicy Bypass -File docs/report/build/build.ps1
# One-time setup of the docx package (kept in the git-ignored .cache/node, which survives reboots):
#   New-Item -ItemType Directory -Force .cache\node; cd .cache\node; npm init -y; npm install docx@9
# Needs: the project venv, Node.js, Microsoft Edge (diagram rendering), Microsoft Word (TOC + PDF export).
param([string]$NodeModules = "")
$ErrorActionPreference = "Continue"
$root = (Resolve-Path "$PSScriptRoot\..\..\..").Path
if (-not $NodeModules) { $NodeModules = Join-Path $root ".cache\node" }
if (-not (Test-Path (Join-Path $NodeModules "node_modules\docx"))) {
    Write-Error "docx package not found in $NodeModules\node_modules. Run the one-time setup in this script's header."; exit 1
}
$report = Join-Path $root "docs\report"
Set-Location $root
$env:PYTHONIOENCODING = "utf-8"

& .\.venv\Scripts\python.exe docs\report\diagrams\build_diagrams.py | Out-Null
powershell -NoProfile -ExecutionPolicy Bypass -File docs\report\diagrams\render.ps1 2>$null | Out-Null

# One Markdown file for reading on GitHub (image paths are relative to docs/report/)
$src = Get-ChildItem (Join-Path $report "src") -Filter *.md | Sort-Object Name
$header = "# LLM Observability: Production-style RAG Service`n`nProject Report, Software Design Document (SDD) and System Sequence Diagrams (SSD).`nWord and PDF versions: LLM_Observability_Project_Report.docx / .pdf in this folder.`n`n"
$md = $header + (($src | ForEach-Object { [IO.File]::ReadAllText($_.FullName) }) -join "`n`n")
[IO.File]::WriteAllText((Join-Path $report "PROJECT_REPORT.md"), $md, (New-Object Text.UTF8Encoding($false)))

$today = Get-Date -Format "d MMMM yyyy"
$configs = @(
    @{ out = (Join-Path $report "LLM_Observability_Project_Report.docx"); title = "LLM Observability: Production-style RAG Service";
       subtitle = "Project Report · Software Design Document (SDD) · System Sequence Diagrams (SSD)";
       meta = @("**Repository:** <https://github.com/earlykisses/llm-obseverbility>", "**Version:** 1.1 (Phases 0–13, evaluation round 2: router on, prompt v2 in production)", "**Date:** $today",
                "**Stack:** FastAPI · Qdrant · Redis · Groq · Langfuse · Prometheus · Grafana · Docker · GitHub Actions");
       baseDir = $report; files = (@($src | ForEach-Object { $_.FullName }) + (Join-Path $root "docs\PROMPTS.md") + (Join-Path $root "docs\RAG_ARCHITECTURE_OPTIONS.md")) },
    @{ out = (Join-Path $root "docs\HANDOVER.docx"); title = "Handover Guide";
       subtitle = "Running, operating and extending the LLM Observability RAG service";
       meta = @("**Repository:** <https://github.com/earlykisses/llm-obseverbility>", "**Date:** $today", "**Audience:** an engineer taking over or reusing the project");
       baseDir = (Join-Path $root "docs"); files = @((Join-Path $root "docs\HANDOVER.md")) },
    @{ out = (Join-Path $root "docs\PRESENTATION_SCRIPT.docx"); title = "Presentation Script";
       subtitle = "A 10-12 minute walkthrough with a live demo of the LLM Observability RAG service";
       meta = @("**Repository:** <https://github.com/earlykisses/llm-obseverbility>", "**Date:** $today", "**Run first:** start.bat, then demo.bat --drill");
       baseDir = (Join-Path $root "docs"); files = @((Join-Path $root "docs\PRESENTATION_SCRIPT.md")) }
)
$env:NODE_PATH = (Join-Path $NodeModules "node_modules")
foreach ($c in $configs) {
    $json = Join-Path $env:TEMP ("docbuild_" + [IO.Path]::GetFileNameWithoutExtension($c.out) + ".json")
    [IO.File]::WriteAllText($json, ($c | ConvertTo-Json -Depth 5), (New-Object Text.UTF8Encoding($false)))
    node (Join-Path $PSScriptRoot "md_to_docx.js") $json
    # Stop here if the conversion failed. Otherwise Word re-exports the previous .docx and the PDF silently goes stale
    # (this happened on 2026-12-02/03, when the node_modules folder in a temp directory was cleaned up).
    if ($LASTEXITCODE -ne 0) { Write-Error "md_to_docx failed for $($c.out); nothing exported."; exit 1 }
}
powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "word_export.ps1") ($configs | ForEach-Object { $_.out })
