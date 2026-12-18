#!/usr/bin/env bash
# Set up a local virtual environment and install dependencies.
# Usage: ./setup_env.sh   (then: source .venv/bin/activate)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
echo "Using $($PYTHON --version) from $(command -v "$PYTHON")"
echo "Python 3.10-3.12 is recommended for torch/ultralytics wheels."

if [ ! -d .venv ]; then
    "$PYTHON" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

mkdir -p data/train/images data/train/labels \
         data/val/images data/val/labels \
         data/test/images data/test/labels

echo
echo "Done. Activate the environment with:"
echo "  source .venv/bin/activate"
echo "Then put the dataset under data/ (see README) and run:"
echo "  python train.py --config config.yaml --epochs 100 --batch-size 16"
