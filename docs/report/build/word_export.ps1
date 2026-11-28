# Open each .docx in Microsoft Word, update the table of contents and page fields, save, and export a PDF.
#   powershell -File docs/report/build/word_export.ps1 <file1.docx> [file2.docx ...]
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Files)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    foreach ($f in $Files) {
        $full = (Resolve-Path $f).Path
        $doc = $word.Documents.Open($full, $false, $false)
        foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
        $doc.Fields.Update() | Out-Null
        $doc.Repaginate()
        foreach ($toc in $doc.TablesOfContents) { $toc.UpdatePageNumbers() }
        $doc.Save()
        $pdf = [IO.Path]::ChangeExtension($full, ".pdf")
        $doc.ExportAsFixedFormat($pdf, 17, $false, 0, 0, 0, 0, 0, $true, $true, 1)  # 17 = PDF; bookmarks from headings
        $pages = $doc.ComputeStatistics(2)
        $doc.Close($false)
        Write-Output ("{0} -> {1} ({2} pages)" -f (Split-Path $full -Leaf), (Split-Path $pdf -Leaf), $pages)
    }
} finally {
    $word.Quit()
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($word)
}
