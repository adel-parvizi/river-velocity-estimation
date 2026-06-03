# Water Surface Velocity Estimation

This project estimates water surface velocity from videos using Particle Image Velocimetry (PIV) features extracted with the RIVeR framework and a machine learning regression model.

## Overview

The pipeline consists of three main stages:

1. Extract motion information from water videos using PIV.
2. Generate statistical motion features from the estimated displacement fields.
3. Train a regression model to predict water velocity (m/s).

## Requirements

Install the required dependencies:

```bash
pip install -r requirements.txt
```

The project also depends on the RIVeR repository for PIV computation.

## Configuration

Project paths and parameters are defined in:

```text
data/config.yaml
```

Examples include:

* Design matrix location
* Feature directory
* Trained model location
* Random Forest parameters

## Training

To train the velocity estimation model:

```bash
python scripts/train.py
```

The training pipeline:

1. Loads extracted features.
2. Loads ground-truth velocity labels.
3. Builds the design matrix.
4. Performs GroupKFold cross-validation.
5. Reports MAE and RMSE metrics.
6. Trains a final model on the full dataset.
7. Saves the trained model to the configured model directory.

## Inference

To estimate water velocity from a video:

```bash
python -m scripts.inference "D:\water_velocity_data\Dataset\LaVence.avi"
```

The inference pipeline:

1. Loads the trained model.
2. Reads the input video.
3. Samples frame pairs according to video FPS.
4. Computes PIV displacement fields using RIVeR.
5. Extracts statistical motion features.
6. Predicts water velocity (m/s) for each sample.
7. Reports sample-level and video-level velocity estimates.

## Project Structure

```text
project/
│
├── data/
│   └── config.yaml
│
├── scripts/
│   ├── train.py
│   ├── inference.py
│   ├── features.py
│   └── utils.py
│
├── models/
│
├── results/
│
└── README.md
```

## Notes

### PIV Outputs

The RIVeR framework produces displacement vectors in image coordinates. These values are initially expressed in pixels per frame.

Using the frame sampling interval and video frame rate, the displacement can be converted to pixels per second.

Conversion to physical velocity units (m/s) requires calibration information relating image pixels to real-world distances. Since calibration information is not available for many datasets, the machine learning model is trained to learn the relationship between motion features and ground-truth water velocity measurements.

## License

This project is intended for research and educational purposes.
