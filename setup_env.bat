@echo off
REM Set up a local virtual environment and install dependencies.
REM Usage: setup_env.bat   (then: .venv\Scripts\activate)
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found on PATH. Install Python 3.10-3.12 from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH", then run this script again.
    exit /b 1
)

python --version
echo Python 3.10-3.12 is recommended for torch/ultralytics wheels.

if not exist .venv (
    python -m venv .venv
    if errorlevel 1 exit /b 1
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

if not exist data\train\images mkdir data\train\images
if not exist data\train\labels mkdir data\train\labels
if not exist data\val\images mkdir data\val\images
if not exist data\val\labels mkdir data\val\labels
if not exist data\test\images mkdir data\test\images
if not exist data\test\labels mkdir data\test\labels

echo.
echo Done. Activate the environment with:
echo   .venv\Scripts\activate
echo Then put the dataset under data\ (see README) and run:
echo   python train.py --config config.yaml --epochs 100 --batch-size 16
endlocal
