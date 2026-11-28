# Saved as UTF-8 with BOM: Windows PowerShell 5.1 reads BOM-less scripts as ANSI and breaks on non-ASCII.
# Rebuild every report artifact: diagrams (SVG -> PNG), PROJECT_REPORT.md, the .docx files, and their PDFs.
#   powershell -ExecutionPolicy Bypass -File docs/report/build/build.ps1 -NodeModules <folder containing node_modules/docx>
# Needs: the project venv, Node.js, Microsoft Edge (diagram rendering), Microsoft Word (TOC + PDF export).
param([Parameter(Mandatory = $true)][string]$NodeModules)
$ErrorActionPreference = "Continue"
$root = (Resolve-Path "$PSScriptRoot\..\..\..").Path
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
       meta = @("**Repository:** <https://github.com/earlykisses/llm-obseverbility>", "**Version:** 1.0 (Phases 0–12)", "**Date:** $today",
                "**Stack:** FastAPI · Qdrant · Redis · Groq · Langfuse · Prometheus · Grafana · Docker · GitHub Actions");
       baseDir = $report; files = @($src | ForEach-Object { $_.FullName }) },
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
}
powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "word_export.ps1") ($configs | ForEach-Object { $_.out })
