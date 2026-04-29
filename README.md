# Human Activity Recognition

Deep learning models (LSTM and GRU) for recognizing 12 human activities from inertial sensor data (accelerometer + gyroscope). Best result: **89.98% balanced accuracy** with a 3-layer LSTM. Includes an Android app for real-time on-device inference via TFLite.

---

## Results

| Architecture | Units | Dropout | Balanced Accuracy |
|---|---|---|---|
| 1-layer LSTM | 256 | 0.40 | 80.70% |
| 2-layer LSTM | (128, 128) | 0.55 | 85.99% |
| 2-layer LSTM | (256, 256) | 0.55 | 87.63% |
| 2-layer GRU | (256, 256) | 0.55 | 85.26% |
| **3-layer LSTM** | **(256, 256, 256)** | **0.55** | **89.98%** |
| 3-layer GRU | (256, 256, 256) | 0.55 | 85.62% |
| 3-layer LSTM | (512, 512, 512) | 0.59 | 89.61% |

Confusion matrix on validation set:

![Confusion matrix](docs/val.png)

---

## Dataset

[HAPT (Human Activities and Postural Transitions)](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions) — 12 activity classes from 6-axis IMU sensors (accelerometer + gyroscope).

**Activities:** Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying, and 6 postural transitions.

**Data processing pipeline:**
1. Z-Score Normalization
2. Sliding window (size: 250 samples, shift: 30%)
3. Train / Val / Test split (~70 / 10 / 20%)
4. Oversampling for class imbalance
5. Saved as TFRecord for efficient loading

Dataset distribution and sample sensor signals:

| Dataset distribution | Accelerometer samples | Gyroscope samples |
|---|---|---|
| ![distribution](docs/dataset_analyse.png) | ![acce](docs/acce.png) | ![gyro](docs/gyro.png) |

---

## Quick Start

**Train:**
```bash
python main.py --source_data=HAPT --model_index=2 --Mode=Train
# or:
bash batch_train.sh
```

**Evaluate:**
```bash
python main.py --source_data=HAPT --model_index=2 --Mode=Evaluation --weight_path=stacked_RNN_11.weights.h5
# or:
bash batch_evaluation.sh
```

**Arguments:**

| Flag | Description |
|---|---|
| `--model_index` | `1` = normal model, `2` = stacked model |
| `--Mode` | `Train` or `Evaluation` |
| `--weight_path` | Weights file to evaluate (from `weight/`) |

To change model depth/units, edit `LSTM_UNITS` in [configs/config_HAPT.gin](configs/config_HAPT.gin). For example: `LSTM_UNITS = (256, 256, 256)` for a 3-layer network.

---

## Installation

```bash
pip install -r requirements.txt
```

> The batch scripts (`batch_*.sh`) are written for SLURM cluster environments with GPU allocation.

---

## Android App

Real-time activity recognition on Android using TFLite. Built with Kivy.

See [android_app/README.md](android_app/README.md) for build and deployment instructions.

**How it works:** The app reads accelerometer and gyroscope data from the device, maintains a 250-sample sliding window, normalizes the input, and runs inference with the quantized TFLite model — all on-device, no server required.

---

## Project Structure

```
├── main.py                      # Entry point
├── train.py                     # Training loop
├── tflite.py                    # TFLite model conversion
├── configs/                     # Gin configuration files
├── models/                      # LSTM, GRU, Transformer architectures
├── data_handling/               # HAPT dataset loading and preprocessing
├── eval/                        # Evaluation and metrics
├── util/                        # Utilities
├── weight/                      # Pre-trained weights (.h5)
├── docs/                        # Documentation images
└── android_app/                 # Android application (Kivy + TFLite)
```
