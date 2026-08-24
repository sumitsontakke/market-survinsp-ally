param(
    [string]$Image = "texlive/texlive:latest"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$SourceDir = Join-Path $RepoRoot "submissions\ida_2026\source"
$TexFile = "ida_main_anonymous.tex"
$PdfFile = Join-Path $SourceDir "ida_main_anonymous.pdf"
$BackupPdf = Join-Path $SourceDir "ida_main_anonymous.pdf.bak"

docker version | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Docker is not available. Start Docker Desktop, then rerun this script."
}

if (Test-Path -LiteralPath $PdfFile) {
    Copy-Item -LiteralPath $PdfFile -Destination $BackupPdf -Force
    Remove-Item -LiteralPath $PdfFile -Force
}

try {
    docker run --rm `
        -v "${RepoRoot}:/work" `
        -w "/work/submissions/ida_2026/source" `
        $Image `
        sh -lc "pdflatex -interaction=nonstopmode -halt-on-error $TexFile && pdflatex -interaction=nonstopmode -halt-on-error $TexFile"
    if ($LASTEXITCODE -ne 0) {
        throw "Docker pdflatex build failed."
    }

    if (-not (Test-Path -LiteralPath $PdfFile)) {
        throw "PDF build failed: $PdfFile was not created."
    }

    if (Test-Path -LiteralPath $BackupPdf) {
        Remove-Item -LiteralPath $BackupPdf -Force
    }
} catch {
    if ((-not (Test-Path -LiteralPath $PdfFile)) -and (Test-Path -LiteralPath $BackupPdf)) {
        Move-Item -LiteralPath $BackupPdf -Destination $PdfFile -Force
    }
    throw
}

Write-Host "Built: $PdfFile"
