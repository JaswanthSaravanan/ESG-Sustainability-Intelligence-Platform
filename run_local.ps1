# One-command launcher for FastAPI Backend + Streamlit Dashboard UI
$ErrorActionPreference = "Stop"

$py = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    $py = "python"
}

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath $py -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" -PassThru

Start-Sleep -Seconds 3
Write-Host "Starting Streamlit dashboard on http://localhost:8501 ..." -ForegroundColor Green
try {
    & $py -m streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1
} finally {
    if ($backend -and -not $backend.HasExited) {
        Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue
    }
}
