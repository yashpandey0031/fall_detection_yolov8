"""
Video Inference Script for Fall Detection

This script performs fall detection on video input using trained YOLOv8 model.
Detects three classes: standing, falling, and fallen.
"""

import os
import sys
from pathlib import Path
import argparse
import cv2
import torch
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from ultralytics import YOLO
from config.config import (
    MODEL_CONFIG,
    VIDEO_CONFIG,
    FALL_DETECTION_CONFIG,
    CLASS_NAMES,
    RESULTS_DIR,
    MODELS_DIR
)
from utils.helpers import (
    check_gpu_availability,
    load_video,
    draw_detection_box,
    create_video_writer,
    save_detection_results,
    format_time,
    get_timestamp,
    FallDetectionTracker
)


class FallDetector:
    """Fall Detection class for video processing"""
    
    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = '0'
    ):
        """
        Initialize Fall Detector
        
        Args:
            model_path: Path to trained YOLOv8 model
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            device: Device to run inference on
        """
        print("\n" + "="*70)
        print(" "*20 + "FALL DETECTION SYSTEM")
        print("="*70)
        
        # Check GPU
        self.device = check_gpu_availability()
        
        # Load model
        print(f"\n🔧 Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.model.to(device if torch.cuda.is_available() and device != 'cpu' else 'cpu')
        
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        print(f"✓ Model loaded successfully")
        print(f"  Confidence threshold: {conf_threshold}")
        print(f"  IoU threshold: {iou_threshold}")
        
        # Class colors
        self.colors = FALL_DETECTION_CONFIG['bbox_color']
        
        # Fall detection tracker
        self.tracker = None
    
    def detect_frame(self, frame: np.ndarray):
        """
        Detect falls in a single frame
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            Tuple of (annotated_frame, detections)
        """
        # Run inference
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )[0]
        
        detections = []
        annotated_frame = frame.copy()
        
        # Process detections
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            confidences = results.boxes.conf.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy().astype(int)
            
            for box, conf, cls in zip(boxes, confidences, classes):
                # Get class name
                class_name = CLASS_NAMES.get(cls, 'unknown')
                
                # Get color
                color = self.colors.get(class_name, (255, 255, 255))
                
                # Draw detection
                annotated_frame = draw_detection_box(
                    annotated_frame,
                    box,
                    class_name,
                    conf,
                    color,
                    thickness=VIDEO_CONFIG['line_thickness']
                )
                
                # Save detection info
                detections.append({
                    'class': class_name,
                    'confidence': float(conf),
                    'bbox': box.tolist()
                })
        
        return annotated_frame, detections
    
    def process_video(
        self,
        video_path: str,
        output_path: str = None,
        display: bool = False,
        save_detections: bool = True,
        alert_on_fall: bool = True,
        alert_duration: float = 2.0
    ):
        """
        Process video for fall detection
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video (optional)
            display: Display video while processing
            save_detections: Save detection results to JSON
            alert_on_fall: Generate alerts on fall detection
            alert_duration: Duration in seconds to trigger alert
        """
        print(f"\n📹 Processing video: {video_path}")
        
        # Load video
        cap, video_props = load_video(video_path)
        
        print(f"\n📊 Video Properties:")
        print(f"  Resolution: {video_props['width']}x{video_props['height']}")
        print(f"  FPS: {video_props['fps']}")
        print(f"  Total Frames: {video_props['total_frames']}")
        print(f"  Duration: {format_time(video_props['duration'])}")
        
        # Setup video writer
        writer = None
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            writer = create_video_writer(
                str(output_path),
                video_props['fps'],
                video_props['width'],
                video_props['height']
            )
            print(f"\n💾 Output will be saved to: {output_path}")
        
        # Initialize tracker for alert system
        if alert_on_fall:
            self.tracker = FallDetectionTracker(
                alert_duration=alert_duration,
                fps=video_props['fps']
            )
        
        # Process video
        frame_count = 0
        all_detections = []
        fall_alerts = []
        
        print(f"\n🚀 Starting detection...")
        
        with tqdm(total=video_props['total_frames'], desc="Processing") as pbar:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                frame_count += 1
                
                # Detect falls in frame
                annotated_frame, detections = self.detect_frame(frame)
                
                # Check for falls
                has_fall = any(
                    d['class'] in ['falling', 'fallen'] 
                    for d in detections
                )
                
                # Update tracker and check for alert
                if alert_on_fall and self.tracker:
                    if self.tracker.update(has_fall):
                        timestamp = frame_count / video_props['fps']
                        alert_info = {
                            'frame': frame_count,
                            'timestamp': timestamp,
                            'time_formatted': format_time(timestamp)
                        }
                        fall_alerts.append(alert_info)
                        
                        # Draw alert on frame
                        cv2.putText(
                            annotated_frame,
                            "FALL DETECTED!",
                            (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.5,
                            (0, 0, 255),
                            3
                        )
                
                # Add frame number and timestamp
                timestamp = format_time(frame_count / video_props['fps'])
                cv2.putText(
                    annotated_frame,
                    f"Frame: {frame_count} | Time: {timestamp}",
                    (10, video_props['height'] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )
                
                # Save frame to output video
                if writer:
                    writer.write(annotated_frame)
                
                # Display frame
                if display:
                    cv2.imshow('Fall Detection', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\n⚠ Interrupted by user")
                        break
                
                # Save detections
                if save_detections and detections:
                    all_detections.append({
                        'frame': frame_count,
                        'timestamp': frame_count / video_props['fps'],
                        'detections': detections
                    })
                
                pbar.update(1)
        
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        
        print("\n" + "="*70)
        print("✓ PROCESSING COMPLETE!")
        print("="*70)
        
        # Print summary
        print(f"\n📊 Detection Summary:")
        print(f"  Total Frames Processed: {frame_count}")
        print(f"  Frames with Detections: {len(all_detections)}")
        print(f"  Fall Alerts: {len(fall_alerts)}")
        
        if fall_alerts:
            print(f"\n⚠ Fall Alert Times:")
            for alert in fall_alerts:
                print(f"    - Frame {alert['frame']} at {alert['time_formatted']}")
        
        # Save detection results
        if save_detections and all_detections:
            timestamp = get_timestamp()
            video_name = Path(video_path).stem
            
            # Save detailed detections
            detections_file = RESULTS_DIR / f"{video_name}_detections_{timestamp}.json"
            save_detection_results(
                all_detections,
                str(detections_file),
                format='json'
            )
            
            # Save fall alerts
            if fall_alerts:
                alerts_file = RESULTS_DIR / f"{video_name}_alerts_{timestamp}.json"
                save_detection_results(
                    fall_alerts,
                    str(alerts_file),
                    format='json'
                )
                print(f"✓ Fall alerts saved to: {alerts_file}")
        
        return all_detections, fall_alerts
    
    def process_webcam(
        self,
        camera_id: int = 0,
        output_path: str = None,
        alert_on_fall: bool = True,
        alert_duration: float = 2.0
    ):
        """
        Process webcam feed for real-time fall detection
        
        Args:
            camera_id: Camera device ID
            output_path: Path to save output video (optional)
            alert_on_fall: Generate alerts on fall detection
            alert_duration: Duration in seconds to trigger alert
        """
        print(f"\n📹 Starting webcam feed (Camera {camera_id})")
        print("Press 'q' to quit")
        
        # Open webcam
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"❌ Error: Cannot open camera {camera_id}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps == 0:
            fps = 30  # Default FPS
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        
        # Setup video writer
        writer = None
        if output_path:
            writer = create_video_writer(output_path, fps, width, height)
            print(f"  Recording to: {output_path}")
        
        # Initialize tracker
        if alert_on_fall:
            self.tracker = FallDetectionTracker(
                alert_duration=alert_duration,
                fps=fps
            )
        
        frame_count = 0
        
        print("\n🚀 Starting real-time detection...")
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    print("⚠ Failed to grab frame")
                    break
                
                frame_count += 1
                
                # Detect falls
                annotated_frame, detections = self.detect_frame(frame)
                
                # Check for falls
                has_fall = any(
                    d['class'] in ['falling', 'fallen']
                    for d in detections
                )
                
                # Update tracker
                if alert_on_fall and self.tracker:
                    if self.tracker.update(has_fall):
                        print(f"\n⚠ FALL DETECTED at frame {frame_count}!")
                        
                        # Draw alert
                        cv2.putText(
                            annotated_frame,
                            "FALL DETECTED!",
                            (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.5,
                            (0, 0, 255),
                            3
                        )
                
                # Add FPS counter
                cv2.putText(
                    annotated_frame,
                    f"Frame: {frame_count}",
                    (10, height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )
                
                # Save frame
                if writer:
                    writer.write(annotated_frame)
                
                # Display
                cv2.imshow('Fall Detection - Webcam', annotated_frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        except KeyboardInterrupt:
            print("\n⚠ Interrupted by user")
        
        finally:
            # Cleanup
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            
            print(f"\n✓ Webcam processing stopped")
            print(f"  Total frames processed: {frame_count}")


def main():
    parser = argparse.ArgumentParser(
        description='Fall Detection Video Inference'
    )
    
    # Model arguments
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained YOLOv8 model'
    )
    parser.add_argument(
        '--conf',
        type=float,
        default=0.25,
        help='Confidence threshold'
    )
    parser.add_argument(
        '--iou',
        type=float,
        default=0.45,
        help='IoU threshold for NMS'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='0',
        help='Device to run inference on (0, cpu)'
    )
    
    # Input arguments
    parser.add_argument(
        '--video',
        type=str,
        default=None,
        help='Path to input video file'
    )
    parser.add_argument(
        '--webcam',
        action='store_true',
        help='Use webcam for real-time detection'
    )
    parser.add_argument(
        '--camera-id',
        type=int,
        default=0,
        help='Webcam camera ID (default: 0)'
    )
    
    # Output arguments
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to save output video'
    )
    parser.add_argument(
        '--display',
        action='store_true',
        help='Display video while processing'
    )
    parser.add_argument(
        '--save-detections',
        action='store_true',
        default=True,
        help='Save detection results to JSON'
    )
    
    # Alert arguments
    parser.add_argument(
        '--alert-on-fall',
        action='store_true',
        default=True,
        help='Generate alerts on fall detection'
    )
    parser.add_argument(
        '--alert-duration',
        type=float,
        default=2.0,
        help='Duration in seconds to trigger alert (default: 2.0)'
    )
    
    args = parser.parse_args()
    
    # Validate input
    if not args.webcam and not args.video:
        parser.error("Either --video or --webcam must be specified")
    
    # Initialize detector
    detector = FallDetector(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device
    )
    
    # Process video or webcam
    if args.webcam:
        detector.process_webcam(
            camera_id=args.camera_id,
            output_path=args.output,
            alert_on_fall=args.alert_on_fall,
            alert_duration=args.alert_duration
        )
    else:
        detector.process_video(
            video_path=args.video,
            output_path=args.output,
            display=args.display,
            save_detections=args.save_detections,
            alert_on_fall=args.alert_on_fall,
            alert_duration=args.alert_duration
        )


if __name__ == '__main__':
    main()
