# Water Velocity Estimation Pipeline

This repository provides a complete pipeline for estimating water velocity from videos using **PIV (Particle Image Velocimetry)** and a **Random Forest model**. The pipeline includes frame extraction, sample processing, feature extraction, model training, and velocity inference.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Requirements](#requirements)
3. [Usage](#usage)
    - [1. Extract Frame Pairs](#1-extract-frame-pairs)
    - [2. Process Samples (Run PIV)](#2-process-samples-run-piv)
    - [3. Extract Features](#3-extract-features)
    - [4. Train Random Forest Model](#4-train-random-forest-model)
    - [5. Predict Velocity for a Video](#5-predict-velocity-for-a-video)
4. [Configuration](#configuration)
5. [Data Flow Overview](#data-flow-overview)

---

## Project Structure

```text
RIVeR/
├─ data/
│  ├─ config.yaml
│  ├─ design_matrix.csv
│  └─ random_forest_velocity.pkl
├─ scripts/
│  ├─ extract_samples.py       # Extract frame pairs from videos
│  ├─ process_samples.py       # Run PIV on all samples
│  ├─ extract_features.py      # Build design matrix
│  ├─ train.py                 # Train Random Forest model
│  └─ inference.py             # Predict velocity for a video
├─ README.md
└─ ...
```

---

## Requirements

- Python 3.9+
- `numpy`, `pandas`, `scikit-learn`, `opencv-python`, `pyyaml`, `joblib`
- RIVeR dependencies for PIV (`river.core.piv_pipeline`)

Install dependencies with:

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Extract Frame Pairs

Extract frames from videos for processing:

```bash
python -m scripts.extract_samples \
    --input "D:\water_velocity_data\Dataset\Input" \
    --output "D:\water_velocity_data\Dataset\Samples"
```

- **Input:** Folder containing videos
- **Output:** Folder where extracted frame pairs will be saved (`Samples/.../sample_XXXX`)

### 2. Process Samples (Run PIV)

Run PIV analysis on extracted samples:

```bash
python -m scripts.process_samples \
    --input_dir "D:\water_velocity_data\Dataset\Samples" \
    --output_file "D:\water_velocity_data\Dataset"
```

- **Input:** Folder containing sample subfolders
- **Output:** `result_*.json` files containing PIV results for each video

### 3. Extract Features

Build the design matrix from PIV results:

```bash
python -m scripts.extract_features \
    --input_dir "D:\water_velocity_data\Dataset" \
    --output_dir "D:\water_velocity_data\Dataset"
```

- **Input:** Folder containing `result_*.json` PIV files
- **Output:** `design_matrix.csv` ready for model training

### 4. Train Random Forest Model

Train the Random Forest model using the design matrix:

```bash
python -m scripts.train \
    --design_matrix "F:\Projects\Water Velocity Estimation\RIVeR\data\design_matrix.csv" \
    --model_output "F:\Projects\Water Velocity Estimation\RIVeR\data\random_forest_velocity.pkl"
```

- **Input:** Design matrix CSV
- **Output:** Pickled Random Forest model

### 5. Predict Velocity for a Video

Run inference on a new video:

```bash
python -m scripts.inference "D:\water_velocity_data\Dataset\LaVence.avi"
```

- **Output:** Prints mean, median, and standard deviation of velocity

---

## Configuration

All paths and constants can be set in `data/config.yaml`.

Example:

```yaml
paths:
  design_matrix_dir: "./data/design_matrix.csv"
  model_dir: "./data/random_forest_velocity.pkl"
  features_dir: "./data/features"
constants:
  estimators_number: 100
  max_samples: 500
```

Override config values using command-line arguments for `train.py` and other scripts.

---

## Data Flow Overview

```
Videos → Extracted Frames (Samples) → PIV Analysis → Features (Design Matrix)
       → Random Forest Training → Trained Model → Inference on New Video
```

- **Step 1:** Videos are split into frame pairs using `extract_samples.py`
- **Step 2:** PIV analysis is run on each frame pair with `process_samples.py`
- **Step 3:** Features are extracted from PIV results using `extract_features.py`
- **Step 4:** Random Forest model is trained on the design matrix with `train.py`
- **Step 5:** Velocity is predicted for new videos using `inference.py`
