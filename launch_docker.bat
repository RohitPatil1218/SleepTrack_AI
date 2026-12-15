@echo off
setlocal enabledelayedexpansion
title Sleep Forecasting Platform - Docker Launcher
cd /d "%~dp0"

echo =====================================================================
echo  Personalized Sleep Forecasting Platform - Docker Environment
echo =====================================================================
echo.

:: Check if Docker is installed and running
echo [1/4] Checking Docker status...
docker info >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Docker is not running or not installed.
    echo Please make sure Docker Desktop is installed and started, then try again.
    echo.
    pause
    exit /b 1
)
echo [OK] Docker daemon is running.
echo.

:: Start services using Docker Compose
echo [2/4] Building and starting Docker containers (PostgreSQL + Streamlit Dashboard)...
docker-compose up -d --build
if %errorlevel% neq 0 (
    echo [ERROR] Failed to start Docker containers.
    echo Check the error output above or run: docker-compose logs
    pause
    exit /b 1
)
echo [OK] Containers started.
echo.

:: Wait for application health check
echo [3/4] Waiting for Sleep Forecasting Dashboard to become ready...
set "HEALTH_URL=http://127.0.0.1:8501/_stcore/health"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ready=$false; for($i=0; $i -lt 90; $i++){ $health = & curl.exe --max-time 2 -sS '%HEALTH_URL%' 2>$null; if($LASTEXITCODE -eq 0 -and $health -eq 'ok'){ $ready=$true; break }; Start-Sleep -Seconds 1 }; if($ready){ exit 0 }; exit 1"

if %errorlevel% neq 0 (
    echo [WARNING] The dashboard is still starting up. You can inspect logs with: docker-compose logs -f
) else (
    echo [OK] Dashboard is healthy and operational!
)
echo.

:: Open Dashboard in Browser
echo [4/4] Launching web browser at http://localhost:8501 ...
start "" "http://localhost:8501"

echo.
echo =====================================================================
echo  Sleep Forecasting Services Running:
echo   - Web Dashboard:     http://localhost:8501
echo   - PostgreSQL DB:     localhost:5432 (DB: sleep_health_db, User: postgres)
echo.
echo  Useful Commands:
echo   - View live logs:    docker-compose logs -f
echo   - Stop containers:   docker-compose down
echo   - Stop and wipe DB:  docker-compose down -v
echo =====================================================================
echo.
pause
