"""
Configuration file for Fall Detection Model
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "config"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Dataset paths
TRAIN_IMAGES = DATA_DIR / "images" / "train"
VAL_IMAGES = DATA_DIR / "images" / "val"
TEST_IMAGES = DATA_DIR / "images" / "test"
TRAIN_LABELS = DATA_DIR / "labels" / "train"
VAL_LABELS = DATA_DIR / "labels" / "val"
TEST_LABELS = DATA_DIR / "labels" / "test"

# YOLOv8 Model Configuration
MODEL_CONFIG = {
    "model_name": "yolov8n.pt",  # Options: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
    "input_size": 640,
    "conf_threshold": 0.25,  # Confidence threshold for detection
    "iou_threshold": 0.45,   # IoU threshold for NMS
}

# Training Configuration
TRAINING_CONFIG = {
    "epochs": 100,
    "batch_size": 16,
    "learning_rate": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3,
    "patience": 50,  # Early stopping patience
    "save_period": 10,  # Save checkpoint every N epochs
    "workers": 8,  # Number of dataloader workers
    "device": "0",  # GPU device, or "cpu"
    "mixed_precision": True,  # Use AMP for training
}

# Data Augmentation
AUGMENTATION_CONFIG = {
    "hsv_h": 0.015,  # HSV-Hue augmentation
    "hsv_s": 0.7,    # HSV-Saturation augmentation
    "hsv_v": 0.4,    # HSV-Value augmentation
    "degrees": 0.0,  # Rotation (+/- deg)
    "translate": 0.1,  # Translation (+/- fraction)
    "scale": 0.5,    # Scale (+/- gain)
    "shear": 0.0,    # Shear (+/- deg)
    "perspective": 0.0,  # Perspective (+/- fraction)
    "flipud": 0.0,   # Flip up-down (probability)
    "fliplr": 0.5,   # Flip left-right (probability)
    "mosaic": 1.0,   # Mosaic augmentation (probability)
    "mixup": 0.0,    # MixUp augmentation (probability)
}

# Video Inference Configuration
VIDEO_CONFIG = {
    "fps": 30,  # Output video FPS
    "show_conf": True,  # Show confidence score
    "show_labels": True,  # Show class labels
    "line_thickness": 2,  # Bounding box line thickness
    "save_txt": True,  # Save detection results to txt
    "save_video": True,  # Save output video
}

# Fall Detection Specific Configuration
FALL_DETECTION_CONFIG = {
    "fall_threshold": 0.6,  # Confidence threshold specifically for fall detection
    "alert_duration": 2,  # Alert if fall detected for N consecutive seconds
    "bbox_color": {
        "standing": (0, 255, 0),  # Green
        "falling": (0, 165, 255),  # Orange
        "fallen": (0, 0, 255),     # Red
    }
}

# Class names
CLASS_NAMES = {
    0: "standing",
    1: "falling",
    2: "fallen"
}

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, RESULTS_DIR, 
                  TRAIN_IMAGES, VAL_IMAGES, TEST_IMAGES,
                  TRAIN_LABELS, VAL_LABELS, TEST_LABELS]:
    directory.mkdir(parents=True, exist_ok=True)
