#!/usr/bin/env python3
"""
Train a YOLO model to detect safety objects in space station imagery.

Written for the Duality AI Space Station Challenge (Safety Object
Detection). The dataset is not included in this repo -- see README.md
for the expected layout under data/.

Heavy dependencies (torch, ultralytics) are imported lazily, so
`python train.py --help` and the missing-dataset checks work even
before `pip install -r requirements.txt` has been run.
"""

import argparse
import logging
import sys
from pathlib import Path

MISSING_DEPS_HINT = (
    "Install the dependencies first:\n"
    "  python -m venv .venv && source .venv/bin/activate   (Windows: .venv\\Scripts\\activate)\n"
    "  pip install -r requirements.txt"
)

DATASET_HINT = (
    "Expected layout (dataset is not included in this repo, see README.md):\n"
    "  data/train/images/  data/train/labels/\n"
    "  data/val/images/    data/val/labels/\n"
    "Labels are YOLO-format .txt files, one per image."
)


def _import_torch():
    try:
        import torch
    except ImportError:
        sys.exit(f"Error: PyTorch is not installed.\n{MISSING_DEPS_HINT}")
    return torch


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('training.log'),
            logging.StreamHandler(sys.stdout),
        ],
    )


def check_environment():
    """Print Python / PyTorch / CUDA info."""
    torch = _import_torch()
    print("Checking environment...")
    print(f"Python version: {sys.version.split()[0]}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"GPU count: {torch.cuda.device_count()}")
    return torch


def validate_dataset(data_path):
    """Check the train/val image+label folders exist and are non-empty."""
    problems = []
    for folder in ('train/images', 'train/labels', 'val/images', 'val/labels'):
        full_path = Path(data_path) / folder
        if not full_path.is_dir():
            problems.append(f"missing folder: {full_path}")
        elif not any(full_path.iterdir()):
            problems.append(f"empty folder: {full_path}")
    if problems:
        print("Error: dataset is not ready for training:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print(DATASET_HINT, file=sys.stderr)
        return False
    return True


def train_model(config_path, model_name='yolov8n.pt', epochs=100,
                imgsz=640, batch_size=16, device='auto'):
    """Train YOLO with the dataset described by config_path."""
    try:
        import yaml
    except ImportError:
        sys.exit(f"Error: PyYAML is not installed.\n{MISSING_DEPS_HINT}")
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit(f"Error: ultralytics is not installed.\n{MISSING_DEPS_HINT}")
    torch = _import_torch()

    with open(config_path) as file:
        config = yaml.safe_load(file) or {}
    if 'names' not in config or 'nc' not in config:
        sys.exit(f"Error: {config_path} must define 'nc' and 'names' "
                 "(see the config.yaml in this repo).")

    if device == 'auto':
        device = 0 if torch.cuda.is_available() else 'cpu'

    # A bare name like yolov8n.pt is a stock Ultralytics checkpoint and
    # will be downloaded (~6 MB) on first use; a path must exist locally.
    model = YOLO(model_name)

    train_params = {
        'data': config_path,
        'epochs': epochs,
        'imgsz': imgsz,
        'batch': batch_size,
        'name': 'space_station_safety_detection',
        'project': './runs/train',
        'exist_ok': True,
        'device': device,
        'workers': 4,
        'seed': 42,
        'patience': 50,
        'verbose': True,
    }
    logging.info("Starting model training...")
    logging.info(f"Training parameters: {train_params}")
    results = model.train(**train_params)
    logging.info("Training completed successfully!")
    return model, results


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Train YOLO model for space station safety detection. '
                    'Requires the dataset under data/ (see README.md).')
    parser.add_argument('--config', default='config.yaml',
                        help='Path to dataset config file (default: config.yaml)')
    parser.add_argument('--data', default='./data',
                        help='Path to data directory used for the pre-flight '
                             'check (default: ./data). Keep it consistent '
                             'with the "path" entry in --config.')
    parser.add_argument('--model', default='yolov8n.pt',
                        help='Starting checkpoint: a stock Ultralytics name '
                             '(downloaded on first use) or a local .pt path '
                             '(default: yolov8n.pt)')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--img-size', type=int, default=640, help='Image size')
    parser.add_argument('--device', default='auto',
                        help='Device to use (auto, cpu, 0, 1, ...; default: auto)')
    args = parser.parse_args(argv)

    if not Path(args.config).is_file():
        parser.error(f"config file not found: {args.config}")
    if ('/' in args.model or '\\' in args.model) and not Path(args.model).is_file():
        parser.error(f"model file not found: {args.model}")
    if not validate_dataset(args.data):
        return 2

    setup_logging()
    check_environment()
    try:
        _, results = train_model(
            config_path=args.config,
            model_name=args.model,
            epochs=args.epochs,
            imgsz=args.img_size,
            batch_size=args.batch_size,
            device=args.device,
        )
    except Exception as e:  # training errors: one clear line, no traceback
        logging.error(f"Training failed: {e}")
        return 1

    print("\n" + "=" * 50)
    print("TRAINING COMPLETED")
    print("=" * 50)
    print("Best weights: runs/train/space_station_safety_detection/weights/best.pt")
    print(f"Results: {results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
