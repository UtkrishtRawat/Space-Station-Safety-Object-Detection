#!/bin/bash
# Space Station Safety Detection - Environment Setup Script
# Duality AI Hackathon 2025

echo "Setting up Space Station Safety Detection Environment..."
echo "======================================================"

# Create conda environment
echo "Creating conda environment 'space_detection'..."
conda create -n space_detection python=3.9 -y

# Activate environment
echo "Activating environment..."
conda activate space_detection

# Install PyTorch with CUDA support (adjust based on your CUDA version)
echo "Installing PyTorch..."
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# Install requirements
echo "Installing Python packages..."
pip install -r requirements.txt

# Create directory structure
echo "Creating project directories..."
mkdir -p data/{train,val,test}/{images,labels}
mkdir -p models
mkdir -p results
mkdir -p docs

echo "Environment setup completed!"
echo "==============================="
echo "To activate the environment, run:"
echo "conda activate space_detection"
echo ""
echo "Directory structure created:"
echo "├── data/"
echo "│   ├── train/{images,labels}/"
echo "│   ├── val/{images,labels}/"  
echo "│   └── test/{images,labels}/"
echo "├── models/"
echo "├── results/"
echo "└── docs/"
