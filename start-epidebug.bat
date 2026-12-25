@echo off
setlocal
cd /d "%~dp0"

set "URL=http://127.0.0.1:8000"
set "PORT=8000"

where python >nul 2>&1
if errorlevel 1 (
  echo Python was not found on PATH. Install Python 3.11+ from python.org and run this script again.
  exit /b 1
)

echo Checking EpiDebug dependencies...
python -c "import fastapi, uvicorn" >nul 2>&1
if errorlevel 1 (
  echo Installing package with web extras ^(first run may take a minute^)...
  python -m pip install -e ".[web]" || exit /b 1
)

echo.
echo Starting EpiDebug at %URL%
echo   - Sample: machining/battery  ^(mock_data/dump_demo^)
echo   - Sample: CNC full dump      ^(mock_data/full_dump_demo^)
echo   Close this window to stop the server.
echo.

start "" "%URL%"

python -m uvicorn web.app:app --host 127.0.0.1 --port %PORT%
