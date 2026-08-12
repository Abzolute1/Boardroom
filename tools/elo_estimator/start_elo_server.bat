@echo off
setlocal
cd /d "%~dp0..\.."
set "BOARDROOM_ROOT=%CD%"
set "BOARDROOM_ELO_DEVICE=cuda"
set "BOARDROOM_ELO_PORT=18765"
set "ELO_DEVICE=cuda"
set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
set "PYTHONWARNINGS=ignore"
set "PYTHONPATH=%CD%\tools\elo_estimator\src"
set "PY=%CD%\training\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [elo] python venv missing: %PY%
  exit /b 1
)
"%PY%" "%CD%\tools\elo_estimator\elo_server.py"
endlocal
