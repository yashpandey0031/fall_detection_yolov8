"""
Quick Start Example for Fall Detection

This script demonstrates basic usage of the fall detection system.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

from scripts.detect import FallDetector
from utils.helpers import check_gpu_availability


def example_video_detection():
    """
    Example: Detect falls in a video file
    """
    print("\n" + "="*70)
    print("EXAMPLE: Video Fall Detection")
    print("="*70)
    
    # Configuration
    model_path = "models/best.pt"  # Path to your trained model
    video_path = "test_video.mp4"   # Path to your test video
    output_path = "results/output_video.mp4"
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"\n⚠️ Model not found: {model_path}")
        print("Please train a model first using: python scripts/train.py")
        return
    
    # Check if video exists
    if not Path(video_path).exists():
        print(f"\n⚠️ Video not found: {video_path}")
        print("Please provide a video file to test.")
        return
    
    # Initialize detector
    print("\n1️⃣ Initializing Fall Detector...")
    detector = FallDetector(
        model_path=model_path,
        conf_threshold=0.25,
        iou_threshold=0.45,
        device='0'  # Use '0' for GPU, 'cpu' for CPU
    )
    
    # Process video
    print("\n2️⃣ Processing video...")
    detections, alerts = detector.process_video(
        video_path=video_path,
        output_path=output_path,
        display=False,  # Set True to display video while processing
        save_detections=True,
        alert_on_fall=True,
        alert_duration=2.0
    )
    
    # Print results
    print("\n3️⃣ Results:")
    print(f"   Total detection frames: {len(detections)}")
    print(f"   Fall alerts: {len(alerts)}")
    
    if alerts:
        print("\n   ⚠️ Falls detected at:")
        for alert in alerts:
            print(f"      - Frame {alert['frame']} ({alert['time_formatted']})")
    else:
        print("\n   ✓ No falls detected")
    
    print(f"\n   Output saved to: {output_path}")


def example_webcam_detection():
    """
    Example: Real-time fall detection from webcam
    """
    print("\n" + "="*70)
    print("EXAMPLE: Real-time Webcam Fall Detection")
    print("="*70)
    
    # Configuration
    model_path = "models/best.pt"
    camera_id = 0  # Default webcam
    output_path = "results/webcam_recording.mp4"  # Optional: save recording
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"\n⚠️ Model not found: {model_path}")
        print("Please train a model first using: python scripts/train.py")
        return
    
    # Initialize detector
    print("\n1️⃣ Initializing Fall Detector...")
    detector = FallDetector(
        model_path=model_path,
        conf_threshold=0.25,
        iou_threshold=0.45,
        device='0'
    )
    
    # Process webcam
    print("\n2️⃣ Starting webcam detection...")
    print("   Press 'q' to quit")
    
    detector.process_webcam(
        camera_id=camera_id,
        output_path=output_path,  # Set to None to not save
        alert_on_fall=True,
        alert_duration=2.0
    )


def example_training():
    """
    Example: Train a fall detection model
    """
    print("\n" + "="*70)
    print("EXAMPLE: Training Fall Detection Model")
    print("="*70)
    
    print("\n💡 To train a model, use the following command:\n")
    
    print("Basic training:")
    print("  python scripts/train.py --model yolov8n.pt --epochs 100 --batch-size 16\n")
    
    print("Advanced training:")
    print("  python scripts/train.py \\")
    print("      --model yolov8s.pt \\")
    print("      --epochs 200 \\")
    print("      --batch-size 32 \\")
    print("      --img-size 640 \\")
    print("      --device 0 \\")
    print("      --patience 50\n")
    
    print("Resume training:")
    print("  python scripts/train.py --resume\n")


def example_data_preparation():
    """
    Example: Prepare dataset for training
    """
    print("\n" + "="*70)
    print("EXAMPLE: Data Preparation")
    print("="*70)
    
    print("\n💡 To prepare your dataset, follow these steps:\n")
    
    print("1. Split dataset into train/val/test:")
    print("   python scripts/prepare_data.py --action split \\")
    print("       --images-dir path/to/images \\")
    print("       --labels-dir path/to/labels \\")
    print("       --train-ratio 0.7 \\")
    print("       --val-ratio 0.2 \\")
    print("       --test-ratio 0.1\n")
    
    print("2. View dataset statistics:")
    print("   python scripts/prepare_data.py --action stats\n")
    
    print("3. Visualize annotations:")
    print("   python scripts/prepare_data.py --action visualize \\")
    print("       --images-dir data/images/train \\")
    print("       --labels-dir data/labels/train \\")
    print("       --output-dir data/visualizations \\")
    print("       --num-samples 10\n")


def main():
    """
    Main function to run examples
    """
    print("\n" + "="*70)
    print(" "*15 + "FALL DETECTION - QUICK START")
    print("="*70)
    
    # Check GPU
    check_gpu_availability()
    
    # Show menu
    print("\n📋 Available Examples:\n")
    print("  1. Data Preparation")
    print("  2. Training")
    print("  3. Video Detection")
    print("  4. Webcam Detection (Real-time)")
    print("  0. Exit")
    
    while True:
        try:
            choice = input("\n👉 Select an example (0-4): ").strip()
            
            if choice == '0':
                print("\n👋 Goodbye!")
                break
            elif choice == '1':
                example_data_preparation()
            elif choice == '2':
                example_training()
            elif choice == '3':
                example_video_detection()
            elif choice == '4':
                example_webcam_detection()
            else:
                print("⚠️ Invalid choice. Please select 0-4.")
        
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


if __name__ == '__main__':
    main()
