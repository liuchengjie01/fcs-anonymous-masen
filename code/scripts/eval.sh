#!/bin/bash

conda activate MASen

# ============================================
# Model Prediction Script
# Purpose: Run inference using trained model on trajectory data
# ============================================

# Model parameters
# --model-path: Path to the trained model weight file (relative to project)
# --threshold:  It will be output from train stage, you should read it from train stage and specified when test
# --benign-data: Path to benign trajectory data for prediction
# --malicious-data: Path to malicious trajectory data for prediction
# --data-source: Data source identifier for dataset type (ghostei = GhostEI dataset, mobile_safety_bench = Mobile Safety Bench dataset, truly_bench = Truly Bench dataset, all = all datasets)
# --task-path: Path to the task file (relative to project)
python predict.py  \
    --model-path "checkpoint/best_model.pth" \
    --threshold 0.0 \
    --benign-data "" \
    --malicious-data "" \
    --data-source "" \
    --task-path ""