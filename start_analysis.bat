@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set PY=.venv\Scripts\python.exe) else (if exist "pdf-env\Scripts\python.exe" (set PY=pdf-env\Scripts\python.exe) else (set PY=python))
%PY% -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)"
if errorlevel 1 (
  echo This dependency lock requires Python 3.12. Create .venv with Python 3.12 and reinstall requirements.txt.
  pause
  exit /b 1
)
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue) { exit 1 }"
if errorlevel 1 (
  echo Port 8501 is already in use. Check the process before closing it.
  pause
  exit /b 1
)
start "" /min cmd /c "timeout /t 5 /nobreak >nul & start msedge --app=http://localhost:8501"
%PY% -m streamlit run app.py --server.headless true --server.address 127.0.0.1
pause
