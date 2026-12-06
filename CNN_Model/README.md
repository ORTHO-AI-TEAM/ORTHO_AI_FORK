# Orthopedic X-ray Classification – CNN Model

## Project Overview
This module classifies vertebrae X-ray images into two categories:
- Normal
- Abnormal (Scoliosis and Spondylolisthesis)

## Model
- Architecture: MobileNetV2
- Approach: Transfer Learning
- Framework: TensorFlow / Keras
- Input image size: 224 × 224
- Output classes: Abnormal and Normal

## Dataset
- Normal: 71 images
- Scoliosis: 188 images
- Spondylolisthesis: 79 images
- Total: 338 images

Scoliosis and Spondylolisthesis are combined into the Abnormal class.

## Dataset Split
- Training: 235 images
- Validation: 50 images
- Testing: 53 images

## Model Evaluation
- Test Accuracy: 94.34%
- Correct predictions: 50 out of 53

## Files
- `orthopedic_mobilenetv2_final.keras` – Trained model
- `class_names.json` – Class label mapping
- `final_results.txt` – Evaluation report
- `orthopedic_cnn_Model.ipynb` – Model development notebook
- `preprocessing.py` – Dataset preprocessing script, if included

## Technologies
- Python
- TensorFlow
- Keras
- MobileNetV2
- Google Colab

## Important
This is an academic project prototype, not a medically validated diagnostic system.