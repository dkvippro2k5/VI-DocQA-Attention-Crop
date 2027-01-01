# Cập nhật mục lục, danh mục hình/bảng/đoạn mã bằng Word rồi xuất PDF. Chạy ở gốc repo.
$ErrorActionPreference = "Stop"
$path = (Resolve-Path "docs/Final_report_Project_2.docx").Path
$word = New-Object -ComObject Word.Application
try {
    $word.Visible = $false; $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($path, $false, $false)
    foreach ($k in 1..2) { foreach ($t in $doc.TablesOfContents) { $t.Update() } }
    $doc.Save()
    $doc.ExportAsFixedFormat(($path -replace "docx$", "pdf"), 17)
    "pages: $($doc.ComputeStatistics(2)); tocs: $($doc.TablesOfContents.Count)"
    foreach ($t in $doc.TablesOfContents) { "entries: $($t.Range.Paragraphs.Count)" }
    $doc.Close($false)
} finally { $word.Quit(); [void][Runtime.InteropServices.Marshal]::ReleaseComObject($word) }
