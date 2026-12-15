@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Project virtual environment was not found.
    echo Run the setup instructions in README.md, then try again.
    pause
    exit /b 1
)

set "HEALTH_URL=http://127.0.0.1:8501/_stcore/health"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$health = & curl.exe --max-time 2 -sS '%HEALTH_URL%' 2>$null; if ($LASTEXITCODE -eq 0 -and $health -eq 'ok') { exit 0 }; exit 1"
if errorlevel 1 (
    start "Sleep Forecasting Dashboard Server" "%~dp0.venv\Scripts\python.exe" -m streamlit run "%~dp0app.py" --server.headless true --server.port 8501 --server.address 127.0.0.1
    powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ready=$false; for($i=0; $i -lt 60; $i++){$health = & curl.exe --max-time 2 -sS '%HEALTH_URL%' 2>$null; if($LASTEXITCODE -eq 0 -and $health -eq 'ok'){$ready=$true; break}; Start-Sleep -Seconds 1}; if($ready){exit 0}; exit 1"
    if errorlevel 1 (
        echo The dashboard did not start. Check the "Sleep Forecasting Dashboard Server" window.
        pause
        exit /b 1
    )
)

start "" "http://localhost:8501"
