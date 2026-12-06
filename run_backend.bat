@echo off
setlocal
echo ========================================================
echo Starting VerifAI Backend Service...
echo ========================================================

set PYTHON_EXE=
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
) else if exist "C:\Users\nisha\python-embed\python.exe" (
    set "PYTHON_EXE=C:\Users\nisha\python-embed\python.exe"
) else (
    where python >nul 2>nul
    if %ERRORLEVEL% equ 0 (
        set "PYTHON_EXE=python"
    )
)

if "%PYTHON_EXE%"=="" (
    echo [ERROR] No Python interpreter found. Please install Python 3.10+ or set up .venv.
    pause
    exit /b 1
)

echo Using Python: %PYTHON_EXE%
echo Opening browser to http://127.0.0.1:7860/
start http://127.0.0.1:7860/

echo Running Uvicorn server on http://127.0.0.1:7860 (Press Ctrl+C to stop)...
"%PYTHON_EXE%" -m uvicorn app:app --host 127.0.0.1 --port 7860 --reload

pause
