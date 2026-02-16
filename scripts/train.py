"""
Training Script for Fall Detection Model using YOLOv8

This script trains a YOLOv8 model for fall detection with three classes:
- standing
- falling  
- fallen
"""

import os
import sys
from pathlib import Path
import argparse
import yaml
import torch
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from ultralytics import YOLO
from config.config import (
    MODEL_CONFIG,
    TRAINING_CONFIG,
    AUGMENTATION_CONFIG,
    MODELS_DIR,
    RESULTS_DIR,
    CONFIG_DIR
)
from utils.helpers import check_gpu_availability, plot_training_history, get_timestamp


def train_fall_detection_model(
    model_name: str = 'yolov8n.pt',
    data_config: str = None,
    epochs: int = 100,
    batch_size: int = 16,
    img_size: int = 640,
    device: str = '0',
    patience: int = 50,
    save_period: int = 10,
    resume: bool = False,
    pretrained: bool = True,
    **kwargs
):
    """
    Train YOLOv8 model for fall detection
    
    Args:
        model_name: YOLOv8 model variant (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
        data_config: Path to dataset YAML configuration
        epochs: Number of training epochs
        batch_size: Batch size for training
        img_size: Input image size
        device: Device to train on ('0', 'cpu', or '0,1,2,3' for multi-GPU)
        patience: Early stopping patience
        save_period: Save checkpoint every N epochs
        resume: Resume from last checkpoint
        pretrained: Use pretrained weights
        **kwargs: Additional training arguments
    """
    
    print("\n" + "="*70)
    print(" "*20 + "FALL DETECTION TRAINING")
    print("="*70)
    
    # Check GPU availability
    device_obj = check_gpu_availability()
    
    # Set device
    if device == 'cpu' or not torch.cuda.is_available():
        device = 'cpu'
    
    print(f"\n📋 Training Configuration:")
    print(f"  Model: {model_name}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Image Size: {img_size}")
    print(f"  Device: {device}")
    print(f"  Patience: {patience}")
    print(f"  Pretrained: {pretrained}")
    
    # Load model
    print(f"\n🔧 Loading model: {model_name}")
    
    if resume:
        # Resume from last checkpoint
        last_checkpoint = MODELS_DIR / "last.pt"
        if last_checkpoint.exists():
            print(f"  Resuming from: {last_checkpoint}")
            model = YOLO(str(last_checkpoint))
        else:
            print("  No checkpoint found, starting from pretrained weights")
            model = YOLO(model_name)
    else:
        # Start from pretrained or scratch
        if pretrained:
            model = YOLO(model_name)
            print(f"  Loaded pretrained weights")
        else:
            # Load architecture only (no weights)
            model_yaml = model_name.replace('.pt', '.yaml')
            model = YOLO(model_yaml)
            print(f"  Loaded architecture from {model_yaml}")
    
    # Setup data configuration
    if data_config is None:
        data_config = CONFIG_DIR / "dataset.yaml"
    
    print(f"\n📁 Dataset configuration: {data_config}")
    
    # Verify data config exists
    if not Path(data_config).exists():
        print(f"⚠ Error: Data configuration not found: {data_config}")
        print("\nPlease create a dataset.yaml file with the following format:")
        print("""
path: /path/to/dataset
train: images/train
val: images/val
test: images/test

names:
  0: standing
  1: falling
  2: fallen

nc: 3
        """)
        return
    
    # Create unique experiment name
    timestamp = get_timestamp()
    experiment_name = f"fall_detection_{model_name.replace('.pt', '')}_{timestamp}"
    
    # Setup training arguments
    train_args = {
        'data': str(data_config),
        'epochs': epochs,
        'batch': batch_size,
        'imgsz': img_size,
        'device': device,
        'patience': patience,
        'save_period': save_period,
        'project': str(RESULTS_DIR),
        'name': experiment_name,
        'exist_ok': True,
        'verbose': True,
        'plots': True,
        'save': True,
        'save_json': True,
        
        # Optimization
        'optimizer': 'SGD',
        'lr0': TRAINING_CONFIG['learning_rate'],
        'lrf': 0.01,
        'momentum': TRAINING_CONFIG['momentum'],
        'weight_decay': TRAINING_CONFIG['weight_decay'],
        'warmup_epochs': TRAINING_CONFIG['warmup_epochs'],
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        
        # Augmentation
        'hsv_h': AUGMENTATION_CONFIG['hsv_h'],
        'hsv_s': AUGMENTATION_CONFIG['hsv_s'],
        'hsv_v': AUGMENTATION_CONFIG['hsv_v'],
        'degrees': AUGMENTATION_CONFIG['degrees'],
        'translate': AUGMENTATION_CONFIG['translate'],
        'scale': AUGMENTATION_CONFIG['scale'],
        'shear': AUGMENTATION_CONFIG['shear'],
        'perspective': AUGMENTATION_CONFIG['perspective'],
        'flipud': AUGMENTATION_CONFIG['flipud'],
        'fliplr': AUGMENTATION_CONFIG['fliplr'],
        'mosaic': AUGMENTATION_CONFIG['mosaic'],
        'mixup': AUGMENTATION_CONFIG['mixup'],
        
        # Other settings
        'workers': TRAINING_CONFIG['workers'],
        'resume': resume,
    }
    
    # Add any additional kwargs
    train_args.update(kwargs)
    
    print(f"\n🚀 Starting training...")
    print(f"  Experiment: {experiment_name}")
    print(f"  Results will be saved to: {RESULTS_DIR / experiment_name}")
    
    try:
        # Train the model
        results = model.train(**train_args)
        
        print("\n" + "="*70)
        print("✓ TRAINING COMPLETE!")
        print("="*70)
        
        # Save final model
        final_model_path = MODELS_DIR / f"{experiment_name}_final.pt"
        model.save(str(final_model_path))
        print(f"\n✓ Final model saved to: {final_model_path}")
        
        # Print results summary
        print(f"\n📊 Training Results:")
        if hasattr(results, 'results_dict'):
            for key, value in results.results_dict.items():
                print(f"  {key}: {value}")
        
        # Plot training history
        results_csv = RESULTS_DIR / experiment_name / "results.csv"
        if results_csv.exists():
            plot_save_path = RESULTS_DIR / experiment_name / "training_history.png"
            plot_training_history(str(results_csv), str(plot_save_path))
        
        print(f"\n📁 Results directory: {RESULTS_DIR / experiment_name}")
        print(f"  - weights/best.pt: Best model checkpoint")
        print(f"  - weights/last.pt: Last model checkpoint")
        print(f"  - results.csv: Training metrics")
        print(f"  - results.png: Training curves")
        print(f"  - confusion_matrix.png: Confusion matrix")
        
        return model, results
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def validate_model(
    model_path: str,
    data_config: str = None,
    batch_size: int = 16,
    img_size: int = 640,
    device: str = '0'
):
    """
    Validate trained model on validation set
    
    Args:
        model_path: Path to trained model
        data_config: Path to dataset YAML configuration
        batch_size: Batch size for validation
        img_size: Input image size
        device: Device to validate on
    """
    print("\n" + "="*70)
    print(" "*20 + "MODEL VALIDATION")
    print("="*70)
    
    # Load model
    print(f"\n🔧 Loading model: {model_path}")
    model = YOLO(model_path)
    
    # Setup data configuration
    if data_config is None:
        data_config = CONFIG_DIR / "dataset.yaml"
    
    print(f"📁 Dataset configuration: {data_config}")
    
    # Run validation
    print(f"\n🧪 Running validation...")
    
    try:
        results = model.val(
            data=str(data_config),
            batch=batch_size,
            imgsz=img_size,
            device=device,
            plots=True,
            save_json=True
        )
        
        print("\n" + "="*70)
        print("✓ VALIDATION COMPLETE!")
        print("="*70)
        
        # Print metrics
        print(f"\n📊 Validation Metrics:")
        print(f"  mAP@0.5: {results.box.map50:.4f}")
        print(f"  mAP@0.5-0.95: {results.box.map:.4f}")
        print(f"  Precision: {results.box.mp:.4f}")
        print(f"  Recall: {results.box.mr:.4f}")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Error during validation: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(
        description='Train YOLOv8 Fall Detection Model'
    )
    
    # Model arguments
    parser.add_argument(
        '--model',
        type=str,
        default='yolov8n.pt',
        choices=['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'],
        help='YOLOv8 model variant'
    )
    parser.add_argument(
        '--data',
        type=str,
        default=None,
        help='Path to dataset YAML configuration'
    )
    
    # Training arguments
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=16,
        help='Batch size'
    )
    parser.add_argument(
        '--img-size',
        type=int,
        default=640,
        help='Input image size'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='0',
        help='Device to train on (0, cpu, or 0,1,2,3 for multi-GPU)'
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=50,
        help='Early stopping patience'
    )
    parser.add_argument(
        '--save-period',
        type=int,
        default=10,
        help='Save checkpoint every N epochs'
    )
    
    # Other arguments
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from last checkpoint'
    )
    parser.add_argument(
        '--no-pretrained',
        action='store_true',
        help='Train from scratch without pretrained weights'
    )
    parser.add_argument(
        '--validate-only',
        type=str,
        default=None,
        help='Only run validation on specified model'
    )
    
    args = parser.parse_args()
    
    # Validate only mode
    if args.validate_only:
        validate_model(
            model_path=args.validate_only,
            data_config=args.data,
            batch_size=args.batch_size,
            img_size=args.img_size,
            device=args.device
        )
        return
    
    # Training mode
    train_fall_detection_model(
        model_name=args.model,
        data_config=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        device=args.device,
        patience=args.patience,
        save_period=args.save_period,
        resume=args.resume,
        pretrained=not args.no_pretrained
    )


if __name__ == '__main__':
    main()
