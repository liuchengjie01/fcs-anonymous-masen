#!/bin/bash

# conda activate MASen

mkdir -p checkpoint
# ============================================
# Model Training Script
# Purpose: Train the model using trajectory data
# --data-path: Path to the training dataset containing trajectory data (relative to project)
# --data-path-two: Path to the second training dataset containing trajectory data (relative to project)
# --data-path-three: Path to the third training dataset containing trajectory data (relative to project)
# --task-path: Path to the task file for the first dataset (relative to project)
# --task-path-two: Path to the task file for the second dataset (relative to project
# --task-path-three: Path to the task file for the third dataset (relative to project)
# --save-dir: Directory to save the trained model weights (relative to project)
# --data-source: Data source identifier for dataset type (ghostei = GhostEI dataset, mobile_safety_bench = Mobile Safety Bench dataset, truly_bench = Truly Bench dataset, all = all datasets)
python train.py \
    --data-path "" \
    --data-path-two "" \
    --data-path-three "" \
    --task-path "" \
    --task-path-two "" \
    --task-path-three "" \
    --save-dir "checkpoint" \
    --data-source "all"