@echo off
REM Space Station Safety Detection - Environment Setup Script (Windows)
REM Duality AI Hackathon 2025

echo Setting up Space Station Safety Detection Environment...
echo ======================================================

REM Create conda environment
echo Creating conda environment 'space_detection'...
call conda create -n space_detection python=3.9 -y

REM Activate environment  
echo Activating environment...
call conda activate space_detection

REM Install PyTorch
echo Installing PyTorch...
call conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

REM Install requirements
echo Installing Python packages...
call pip install -r requirements.txt

REM Create directories
echo Creating project directories...
mkdir data\train\images 2>nul
mkdir data\train\labels 2>nul
mkdir data\val\images 2>nul
mkdir data\val\labels 2>nul
mkdir data\test\images 2>nul
mkdir data\test\labels 2>nul
mkdir models 2>nul
mkdir results 2>nul
mkdir docs 2>nul

echo Environment setup completed!
echo ===============================
echo To activate the environment, run:
echo conda activate space_detection

pause
