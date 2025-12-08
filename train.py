#!/usr/bin/env python3
"""
Space Station Safety Object Detection - Training Script
Duality AI Hackathon 2025

This script trains a YOLO model for detecting safety objects in space station environments.
Designed for the Space Station Challenge: Safety Object Detection #2
"""

import os
import sys
import yaml
import torch
import argparse
from pathlib import Path
from ultralytics import YOLO
import logging

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('training.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )

def check_environment():
    """Check if environment is properly set up"""
    print("Checking environment...")
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"GPU count: {torch.cuda.device_count()}")

def validate_dataset(data_path):
    """Validate dataset structure"""
    required_folders = ['train/images', 'train/labels', 'val/images', 'val/labels']

    for folder in required_folders:
        full_path = Path(data_path) / folder
        if not full_path.exists():
            logging.error(f"Missing required folder: {full_path}")
            return False

        # Check if folder has files
        files = list(full_path.glob('*'))
        if not files:
            logging.warning(f"Empty folder: {full_path}")

    logging.info("Dataset validation completed")
    return True

def train_model(config_path, data_path, model_name='yolov8n.pt', epochs=100, imgsz=640, batch_size=16):
    """Train YOLO model with specified parameters"""

    # Load configuration
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    # Initialize YOLO model
    model = YOLO(model_name)

    # Training parameters
    train_params = {
        'data': config_path,
        'epochs': epochs,
        'imgsz': imgsz,
        'batch': batch_size,
        'name': 'space_station_safety_detection',
        'save': True,
        'cache': False,
        'device': 0 if torch.cuda.is_available() else 'cpu',
        'workers': 4,
        'project': './runs/train',
        'exist_ok': True,
        'pretrained': True,
        'optimizer': 'auto',
        'verbose': True,
        'seed': 42,
        'deterministic': True,
        'single_cls': False,
        'rect': False,
        'cos_lr': False,
        'close_mosaic': 10,
        'resume': False,
        'amp': True,
        'fraction': 1.0,
        'profile': False,
        'patience': 50
    }

    # Start training
    logging.info("Starting model training...")
    logging.info(f"Training parameters: {train_params}")

    try:
        results = model.train(**train_params)
        logging.info("Training completed successfully!")
        return model, results
    except Exception as e:
        logging.error(f"Training failed with error: {str(e)}")
        raise

def main():
    parser = argparse.ArgumentParser(description='Train YOLO model for space station safety detection')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--data', type=str, default='./data', help='Path to data directory')
    parser.add_argument('--model', type=str, default='yolov8n.pt', help='Model to start with')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--img-size', type=int, default=640, help='Image size')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (auto, cpu, 0, 1, ...)')

    args = parser.parse_args()

    # Setup logging
    setup_logging()

    # Check environment
    check_environment()

    # Validate dataset
    if not validate_dataset(args.data):
        logging.error("Dataset validation failed. Please check your data structure.")
        return

    # Train model
    try:
        model, results = train_model(
            config_path=args.config,
            data_path=args.data,
            model_name=args.model,
            epochs=args.epochs,
            imgsz=args.img_size,
            batch_size=args.batch_size
        )

        # Print results summary
        print("\n" + "="*50)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*50)
        print(f"Model saved to: runs/train/space_station_safety_detection/")
        print(f"Best model: runs/train/space_station_safety_detection/weights/best.pt")
        print(f"Training results: {results}")
        print("="*50)

    except Exception as e:
        logging.error(f"Training process failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
