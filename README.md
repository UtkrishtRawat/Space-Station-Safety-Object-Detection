# Space Station Safety Object Detection


This project implements a YOLO-based object detection system for identifying critical safety equipment in space station environments using synthetic data from Duality AI's Falcon platform.

## 🚀 Project Overview

The Space Station Challenge: Safety Object Detection #2 focuses on training an AI model to detect 7 vital pieces of safety equipment under various challenging conditions including:
- Varying lighting conditions
- Object occlusions and overlaps  
- Diverse camera angles and distances

### Target Objects
1. **OxygenTank** - Critical oxygen supply equipment
2. **NitrogenTank** - Nitrogen supply systems
3. **FirstAidBox** - Emergency medical supplies
4. **FireAlarm** - Fire detection systems
5. **SafetySwitchPanel** - Safety control interfaces
6. **EmergencyPhone** - Emergency communication devices
7. **FireExtinguisher** - Fire suppression equipment

## 📁 Project Structure

```
Space_Station_Safety_Detection/
├── data/                      # Dataset directory
│   ├── train/                # Training data
│   │   ├── images/           # Training images
│   │   └── labels/           # YOLO format labels
│   ├── val/                  # Validation data
│   │   ├── images/           # Validation images
│   │   └── labels/           # YOLO format labels
│   └── test/                 # Test data
│       ├── images/           # Test images
│       └── labels/           # YOLO format labels
├── models/                   # Saved models
├── scripts/                  # Utility scripts
├── results/                  # Evaluation results
├── docs/                     # Documentation
├── config.yaml              # Dataset configuration
├── train.py                 # Training script
├── predict.py               # Inference script
├── evaluate.py              # Evaluation script
├── requirements.txt         # Python dependencies
├── setup_env.sh            # Environment setup (Linux/Mac)
├── setup_env.bat           # Environment setup (Windows)
└── README.md               # This file
```

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.9+
- CUDA-capable GPU (recommended)
- Anaconda or Miniconda

### Quick Setup

1. **Clone or download this project**
2. **Run the environment setup script:**

   **For Linux/Mac:**
   ```bash
   chmod +x setup_env.sh
   ./setup_env.sh
   ```

   **For Windows:**
   ```batch
   setup_env.bat
   ```

3. **Activate the environment:**
   ```bash
   conda activate space_detection
   ```

### Manual Setup

1. **Create conda environment:**
   ```bash
   conda create -n space_detection python=3.9 -y
   conda activate space_detection
   ```

2. **Install PyTorch with CUDA:**
   ```bash
   conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
   ```

3. **Install requirements:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Create directory structure:**
   ```bash
   mkdir -p data/{train,val,test}/{images,labels}
   mkdir -p models results docs
   ```

## 📊 Dataset Setup

### Falcon Dataset Integration

1. **Download the dataset from Falcon:**
   - Visit the Falcon dataset page (provided in hackathon documentation)
   - Download the synthetic space station dataset
   - Extract to the `data/` directory

2. **Expected dataset structure after extraction:**
   ```
   data/
   ├── train/
   │   ├── images/    # Training images (.jpg, .png)
   │   └── labels/    # YOLO format labels (.txt)
   ├── val/
   │   ├── images/    # Validation images
   │   └── labels/    # YOLO format labels
   └── test/
       ├── images/    # Test images
       └── labels/    # YOLO format labels (optional)
   ```

### YOLO Label Format
Each label file contains bounding box annotations in YOLO format:
```
class_id center_x center_y width height
```
Where values are normalized to [0, 1].

## 🔧 Usage

### Training the Model

**Basic training:**
```bash
python train.py --config config.yaml --epochs 100 --batch-size 16
```

**Advanced training with custom parameters:**
```bash
python train.py \
    --config config.yaml \
    --epochs 150 \
    --batch-size 32 \
    --img-size 640 \
    --device 0
```

**Training parameters:**
- `--config`: Path to configuration file (default: config.yaml)
- `--epochs`: Number of training epochs (default: 100)
- `--batch-size`: Training batch size (default: 16)
- `--img-size`: Input image size (default: 640)
- `--device`: Device to use (0 for GPU, cpu for CPU)

### Making Predictions

**Single image prediction:**
```bash
python predict.py --model runs/train/space_station_safety_detection/weights/best.pt --source image.jpg --output result.jpg
```

**Batch prediction on directory:**
```bash
python predict.py --model best.pt --source ./test_images/ --output ./results/
```

**Video prediction:**
```bash
python predict.py --model best.pt --source video.mp4 --output result_video.mp4
```

### Model Evaluation

**Run comprehensive evaluation:**
```bash
python evaluate.py --model runs/train/space_station_safety_detection/weights/best.pt --config config.yaml
```

**Evaluation with test images:**
```bash
python evaluate.py \
    --model best.pt \
    --config config.yaml \
    --test-images ./data/test/images/ \
    --conf 0.4
```

This generates:
- Performance metrics (mAP@0.5, precision, recall, F1-score)
- Confusion matrix visualization
- Performance plots by class
- Failure case analysis
- Comprehensive evaluation report

## 📈 Expected Performance Benchmarks

Based on the hackathon requirements:

| Metric | Target | Excellent |
|--------|--------|-----------|
| mAP@0.5 | 40-50% | >70% |
| Precision | >70% | >85% |
| Recall | >70% | >85% |
| Inference Speed | <50ms | <20ms |

## 🏆 Judging Criteria

The hackathon evaluation is based on:

1. **Model Performance (80 points)**
   - mAP@0.5 (Mean Average Precision at IoU=50%)
   - Higher mAP scores indicate better detection accuracy

2. **Documentation & Reporting (20 points)**
   - Clear methodology documentation
   - Structured findings and detailed reporting
   - Well-organized results presentation

3. **Bonus: Use Case Application (15 bonus points)**
   - Create an application using the trained model
   - Describe integration with Falcon for model updates

## 📋 Deliverables Checklist

### Required Deliverables
- [ ] **Trained YOLO Model**
  - [ ] Model weights (.pt file)
  - [ ] Training scripts
  - [ ] Configuration files

- [ ] **Performance Report**
  - [ ] mAP@0.5 scores
  - [ ] Confusion matrix
  - [ ] Failure case analysis

- [ ] **Documentation**
  - [ ] README.md (this file)
  - [ ] Training methodology
  - [ ] Usage instructions

### Bonus Deliverables  
- [ ] **Application Demo**
  - [ ] Working application (web/desktop/mobile)
  - [ ] Integration plan with Falcon
  - [ ] Demo video or executable files

## 🔬 Advanced Features

### Data Augmentation
The training script includes advanced augmentation techniques:
- HSV color space augmentation
- Geometric transformations (scaling, translation)
- Mosaic and MixUp augmentation
- Copy-paste augmentation

### Model Optimization
- Automatic mixed precision (AMP) training
- Learning rate scheduling
- Early stopping with patience
- Model checkpointing

### Evaluation Metrics
- Mean Average Precision (mAP) at various IoU thresholds
- Per-class performance analysis
- Confusion matrix visualization
- Failure case identification and analysis

## 🐛 Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
- Reduce batch size: `--batch-size 8` or `--batch-size 4`
- Reduce image size: `--img-size 416`

**2. Slow Training**
- Ensure CUDA is properly installed
- Check GPU utilization with `nvidia-smi`
- Reduce number of workers if CPU bottleneck

**3. Low mAP Scores**
- Increase training epochs
- Adjust learning rate
- Check data quality and labels
- Increase dataset size through augmentation

**4. Import Errors**
- Ensure all packages are installed: `pip install -r requirements.txt`
- Activate correct environment: `conda activate space_detection`


## 📚 References

- [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)
- [Duality AI Falcon Platform](https://duality.ai/)
- [YOLO Object Detection Papers](https://arxiv.org/abs/2305.09972)




---

