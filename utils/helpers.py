"""
Utility functions for Fall Detection Model
"""

import cv2
import numpy as np
import torch
from pathlib import Path
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
import json
from datetime import datetime


def check_gpu_availability():
    """
    Check if GPU is available for PyTorch
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"✓ GPU available: {gpu_name}")
        print(f"✓ CUDA version: {torch.version.cuda}")
        print(f"✓ Number of GPUs: {torch.cuda.device_count()}")
    else:
        device = torch.device("cpu")
        print("⚠ No GPU available. Using CPU.")
    return device


def load_video(video_path: str) -> Tuple[cv2.VideoCapture, dict]:
    """
    Load video and return capture object with video properties
    
    Args:
        video_path: Path to video file
        
    Returns:
        Tuple of (VideoCapture object, video properties dict)
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    properties = {
        'fps': int(cap.get(cv2.CAP_PROP_FPS)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
    }
    
    return cap, properties


def draw_detection_box(
    frame: np.ndarray,
    bbox: List[float],
    label: str,
    confidence: float,
    color: Tuple[int, int, int],
    thickness: int = 2
) -> np.ndarray:
    """
    Draw bounding box and label on frame
    
    Args:
        frame: Input frame
        bbox: Bounding box coordinates [x1, y1, x2, y2]
        label: Class label
        confidence: Detection confidence
        color: BGR color tuple
        thickness: Line thickness
        
    Returns:
        Frame with drawn detection
    """
    x1, y1, x2, y2 = map(int, bbox)
    
    # Draw bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    # Prepare label text
    text = f"{label}: {confidence:.2f}"
    
    # Calculate text size for background
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    )
    
    # Draw text background
    cv2.rectangle(
        frame,
        (x1, y1 - text_height - baseline - 5),
        (x1 + text_width, y1),
        color,
        -1
    )
    
    # Draw text
    cv2.putText(
        frame,
        text,
        (x1, y1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )
    
    return frame


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes
    
    Args:
        box1: First bounding box [x1, y1, x2, y2]
        box2: Second bounding box [x1, y1, x2, y2]
        
    Returns:
        IoU value
    """
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Calculate intersection area
    x_inter_min = max(x1_min, x2_min)
    y_inter_min = max(y1_min, y2_min)
    x_inter_max = min(x1_max, x2_max)
    y_inter_max = min(y1_max, y2_max)
    
    if x_inter_max < x_inter_min or y_inter_max < y_inter_min:
        return 0.0
    
    intersection = (x_inter_max - x_inter_min) * (y_inter_max - y_inter_min)
    
    # Calculate union area
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def save_detection_results(
    results: List[Dict],
    output_path: str,
    format: str = 'json'
):
    """
    Save detection results to file
    
    Args:
        results: List of detection results
        output_path: Output file path
        format: Output format ('json' or 'txt')
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if format == 'json':
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
    elif format == 'txt':
        with open(output_path, 'w') as f:
            for result in results:
                f.write(f"{result}\n")
    
    print(f"✓ Results saved to: {output_path}")


def create_video_writer(
    output_path: str,
    fps: int,
    width: int,
    height: int,
    codec: str = 'mp4v'
) -> cv2.VideoWriter:
    """
    Create video writer object
    
    Args:
        output_path: Output video path
        fps: Frames per second
        width: Frame width
        height: Frame height
        codec: Video codec
        
    Returns:
        VideoWriter object
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )
    
    return writer


def plot_training_history(
    history_file: str,
    save_path: str = None
):
    """
    Plot training history from YOLOv8 results
    
    Args:
        history_file: Path to results CSV file
        save_path: Path to save plot
    """
    try:
        import pandas as pd
        
        df = pd.read_csv(history_file)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training History', fontsize=16)
        
        # Loss plots
        if 'train/box_loss' in df.columns:
            axes[0, 0].plot(df['train/box_loss'], label='Train Box Loss')
            axes[0, 0].set_title('Box Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
        
        if 'train/cls_loss' in df.columns:
            axes[0, 1].plot(df['train/cls_loss'], label='Train Class Loss')
            axes[0, 1].set_title('Classification Loss')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
        
        # Metrics plots
        if 'metrics/mAP50' in df.columns:
            axes[1, 0].plot(df['metrics/mAP50'], label='mAP@0.5')
            axes[1, 0].set_title('Mean Average Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('mAP')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        if 'metrics/precision' in df.columns and 'metrics/recall' in df.columns:
            axes[1, 1].plot(df['metrics/precision'], label='Precision')
            axes[1, 1].plot(df['metrics/recall'], label='Recall')
            axes[1, 1].set_title('Precision and Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved to: {save_path}")
        
        plt.show()
        
    except Exception as e:
        print(f"⚠ Error plotting training history: {e}")


def format_time(seconds: float) -> str:
    """
    Format seconds to HH:MM:SS
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def get_timestamp() -> str:
    """
    Get current timestamp string
    
    Returns:
        Timestamp string in format YYYYMMDD_HHMMSS
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class FallDetectionTracker:
    """
    Track fall detections over time for alert generation
    """
    def __init__(self, alert_duration: float = 2.0, fps: int = 30):
        """
        Initialize tracker
        
        Args:
            alert_duration: Duration in seconds to trigger alert
            fps: Video frames per second
        """
        self.alert_duration = alert_duration
        self.fps = fps
        self.alert_frames = int(alert_duration * fps)
        self.fall_counter = 0
        self.alert_active = False
        
    def update(self, has_fall: bool) -> bool:
        """
        Update tracker with current frame detection
        
        Args:
            has_fall: Whether fall detected in current frame
            
        Returns:
            True if alert should be triggered
        """
        if has_fall:
            self.fall_counter += 1
        else:
            self.fall_counter = 0
            self.alert_active = False
        
        if self.fall_counter >= self.alert_frames and not self.alert_active:
            self.alert_active = True
            return True
        
        return False
    
    def reset(self):
        """Reset tracker state"""
        self.fall_counter = 0
        self.alert_active = False
