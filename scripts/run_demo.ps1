# Start the local Logfire demo: API on :8000 and Streamlit UI on :8501.
# Local mode: Qdrant stored on disk in .qdrant_local, Groq called directly (no Portkey).
# Needs GROQ_API_KEY and GOOGLE_API_KEY in .env, and Logfire credentials
# (`logfire auth` + `logfire projects use <project>`, or LOGFIRE_TOKEN in .env).
#
#   .\scripts\run_demo.ps1            # start API + UI (ingests first if .qdrant_local is empty)
#   .\scripts\run_demo.ps1 -Ingest    # re-run ingestion first (traced as enterprise-ingestion-service)
#
# Stop with Ctrl+C in this window; the UI window closes with its own Ctrl+C.
param([switch]$Ingest)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

$env:QDRANT_LOCAL_PATH = ".qdrant_local"
$env:LLM_GATEWAY = "groq"
$env:LOGFIRE_CAPTURE_CONTENT = "true"   # show questions, prompts and answers in traces (demo only)
$env:PYTHONIOENCODING = "utf-8"

# The local Qdrant store allows one process at a time, so ingest before starting the API.
if ($Ingest -or -not (Test-Path ".qdrant_local\collection")) {
    & $python -m app.ingestion.processor DATA/true_data true
    if ($LASTEXITCODE -ne 0) { throw "Ingestion failed" }
}

$uiEnv = "`$env:BACKEND_URL='http://127.0.0.1:8000'; `$env:PYTHONIOENCODING='utf-8'"
Start-Process powershell -ArgumentList "-NoExit", "-Command",
    "$uiEnv; & '$python' -m streamlit run ui/app.py --server.port 8501 --browser.gatherUsageStats false"

Write-Host "UI:  http://localhost:8501   API docs: http://127.0.0.1:8000/docs"
& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
