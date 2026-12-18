# Space Station Safety Object Detection

A student project for detecting safety equipment in space station imagery
with YOLO (Ultralytics YOLOv8). It was built around Duality AI's Space
Station Challenge, which uses synthetic images generated on their Falcon
platform.

The idea is simple: given a photo of a station interior, draw boxes around
the safety gear so it can be located quickly. The seven classes are:

| ID | Class |
|----|-------|
| 0 | OxygenTank |
| 1 | NitrogenTank |
| 2 | FirstAidBox |
| 3 | FireAlarm |
| 4 | SafetySwitchPanel |
| 5 | EmergencyPhone |
| 6 | FireExtinguisher |

## What's in this repo (and what isn't)

In the repo:

- `train.py` — trains YOLOv8 on the dataset described by `config.yaml`
- `predict.py` — runs a trained model on an image, a video, or a folder of images
- `evaluate.py` — validation metrics (mAP, precision, recall, F1), a
  confusion matrix, performance plots, and a simple failure-case report
- `config.yaml` — dataset paths and class names for Ultralytics
- `index.html` / `app.js` / `style.css` — a static web page mockup of how
  results could be presented. **No model runs in the browser.** The boxes
  it draws are fixed illustrative examples, not detections.
- `setup_env.sh` / `setup_env.bat` — create a venv and install dependencies

Not in the repo:

- **The dataset.** It comes from Duality AI's Falcon platform / the
  challenge distribution, and I don't have the rights or a stable link to
  redistribute it here. You need to get it through the challenge (or
  generate your own Falcon export) and place it under `data/` as shown below.
- **Trained weights.** There is no `best.pt` in this repo, and I don't have
  a verified accuracy number to report — earlier versions of this README
  and the web page quoted metrics that were placeholders, and those have
  been removed. Any numbers should come from running `evaluate.py` on a
  model you trained yourself.

## Setup

You need Python 3.10–3.12 (3.11 is a safe default; torch/ultralytics
wheels lag behind the newest Python). A CUDA GPU is recommended for
training but not required — CPU training works, just slowly.

```bash
./setup_env.sh            # Linux/macOS
setup_env.bat             # Windows
```

That creates `.venv/`, installs `requirements.txt`, and creates the empty
`data/` folder structure. Activate the environment afterwards:

```bash
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows
```

Or do it manually:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you want a specific CUDA build of PyTorch, install torch first from
[pytorch.org](https://pytorch.org/get-started/locally/) matching your CUDA
version, then run `pip install -r requirements.txt`.

## Dataset layout

Put the Falcon export under `data/` so it matches `config.yaml`:

```
data/
├── train/
│   ├── images/    # .jpg / .png
│   └── labels/    # YOLO-format .txt, same base name as each image
├── val/
│   ├── images/
│   └── labels/
└── test/          # optional
    ├── images/
    └── labels/
```

Each label line is `class_id center_x center_y width height` with values
normalised to 0–1, using the class IDs in the table above. If your export
uses a different folder structure, either rearrange it or edit the `path`,
`train`, `val`, and `test` entries in `config.yaml` (and pass the matching
`--data` folder to `train.py` for its pre-flight check).

## Usage

Train (defaults: 100 epochs, batch 16, image size 640, starting from the
stock `yolov8n.pt`, which Ultralytics downloads — about 6 MB — on first use):

```bash
python train.py --config config.yaml --epochs 100 --batch-size 16
```

Useful flags: `--model` (another stock checkpoint or a local `.pt`),
`--img-size`, `--device` (`auto`, `cpu`, `0`, ...). Run
`python train.py --help` for the full list. Best weights land in
`runs/train/space_station_safety_detection/weights/best.pt`.

Predict on one image, a video, or a folder:

```bash
python predict.py --model runs/train/space_station_safety_detection/weights/best.pt \
    --source image.jpg --output result.jpg --save-json

python predict.py --model runs/train/space_station_safety_detection/weights/best.pt \
    --source video.mp4 --output result_video.mp4

python predict.py --model runs/train/space_station_safety_detection/weights/best.pt \
    --source ./test_images/ --output ./results/
```

Evaluate on the validation split from `config.yaml`:

```bash
python evaluate.py --model runs/train/space_station_safety_detection/weights/best.pt \
    --config config.yaml --test-images ./data/test/images/
```

This writes `evaluation_report.json`, `confusion_matrix.png`, and
`performance_metrics.png` into `results/` (plus `failure_analysis.json`
when `--test-images` is given).

All three scripts check their inputs first and print a plain error message
if the dataset or weights are missing, instead of a traceback. `--help`
works even before the dependencies are installed.

## Limitations

- No dataset and no trained weights are included, so nothing here runs
  end-to-end out of the box; you need the Falcon data first.
- No accuracy has been verified for this code. Treat it as a training /
  inference pipeline, not a proven detector.
- The web page is a presentation mockup only — it is not connected to the
  model, and its boxes are illustrative.
- Training hyperparameters are mostly Ultralytics defaults; I haven't done
  a proper tuning sweep.
- Synthetic Falcon imagery may not transfer well to real station photos
  (lighting, occlusion, and camera angles differ).

## Next steps

- Train on the actual Falcon export and record real metrics from
  `evaluate.py` in this README, with the dataset split used.
- Try a larger checkpoint (`yolov8s.pt` / `yolov8m.pt`) and compare
  accuracy vs. speed.
- Look at per-class failures, especially visually similar tanks and panels.
- Wire the web page to a real backend (or export to ONNX and run it in the
  browser) instead of illustrative boxes.

## References

- [Ultralytics YOLO docs](https://docs.ultralytics.com/)
- [Duality AI](https://duality.ai/) (Falcon synthetic data platform)
