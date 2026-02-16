"""
Data Preparation Script for Fall Detection

This script helps prepare your dataset for YOLOv8 training:
1. Organizes images and labels into train/val/test splits
2. Validates label format
3. Creates dataset statistics
4. Optionally downloads sample datasets
"""

import os
import sys
import shutil
from pathlib import Path
import argparse
import random
from typing import List, Tuple
from tqdm import tqdm
import cv2
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config.config import (
    DATA_DIR, TRAIN_IMAGES, VAL_IMAGES, TEST_IMAGES,
    TRAIN_LABELS, VAL_LABELS, TEST_LABELS, CLASS_NAMES
)


def validate_yolo_label(label_path: str, img_width: int, img_height: int) -> bool:
    """
    Validate YOLO format label file
    
    YOLO format: <class_id> <x_center> <y_center> <width> <height>
    All values are normalized (0-1)
    
    Args:
        label_path: Path to label file
        img_width: Image width
        img_height: Image height
        
    Returns:
        True if valid, False otherwise
    """
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                print(f"⚠ Invalid format in {label_path}: expected 5 values")
                return False
            
            class_id = int(parts[0])
            x_center, y_center, width, height = map(float, parts[1:])
            
            # Validate class ID
            if class_id not in CLASS_NAMES:
                print(f"⚠ Invalid class ID {class_id} in {label_path}")
                return False
            
            # Validate normalized coordinates
            if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                    0 <= width <= 1 and 0 <= height <= 1):
                print(f"⚠ Invalid coordinates in {label_path}: values must be 0-1")
                return False
        
        return True
    
    except Exception as e:
        print(f"⚠ Error validating {label_path}: {e}")
        return False


def split_dataset(
    images_dir: str,
    labels_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42
):
    """
    Split dataset into train/val/test sets
    
    Args:
        images_dir: Directory containing images
        labels_dir: Directory containing labels
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed for reproducibility
    """
    print("\n" + "="*60)
    print("SPLITTING DATASET")
    print("="*60)
    
    # Validate ratios
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.01, \
        "Ratios must sum to 1.0"
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    images_path = Path(images_dir)
    all_images = [
        f for f in images_path.iterdir()
        if f.suffix.lower() in image_extensions
    ]
    
    print(f"✓ Found {len(all_images)} images")
    
    if len(all_images) == 0:
        print("⚠ No images found!")
        return
    
    # Shuffle images
    random.seed(seed)
    random.shuffle(all_images)
    
    # Calculate split indices
    n_train = int(len(all_images) * train_ratio)
    n_val = int(len(all_images) * val_ratio)
    
    train_images = all_images[:n_train]
    val_images = all_images[n_train:n_train + n_val]
    test_images = all_images[n_train + n_val:]
    
    print(f"✓ Train: {len(train_images)}, Val: {len(val_images)}, Test: {len(test_images)}")
    
    # Copy files to respective directories
    splits = [
        (train_images, TRAIN_IMAGES, TRAIN_LABELS, "train"),
        (val_images, VAL_IMAGES, VAL_LABELS, "val"),
        (test_images, TEST_IMAGES, TEST_LABELS, "test")
    ]
    
    labels_path = Path(labels_dir)
    
    for images, img_dest, label_dest, split_name in splits:
        print(f"\n📁 Processing {split_name} split...")
        
        for img_file in tqdm(images, desc=f"Copying {split_name}"):
            # Copy image
            img_dest_path = img_dest / img_file.name
            shutil.copy2(img_file, img_dest_path)
            
            # Copy corresponding label
            label_file = labels_path / f"{img_file.stem}.txt"
            if label_file.exists():
                label_dest_path = label_dest / label_file.name
                shutil.copy2(label_file, label_dest_path)
                
                # Validate label
                img = cv2.imread(str(img_file))
                if img is not None:
                    h, w = img.shape[:2]
                    validate_yolo_label(str(label_file), w, h)
            else:
                print(f"⚠ Warning: Label not found for {img_file.name}")
    
    print("\n✓ Dataset split complete!")


def create_dataset_statistics(data_dir: Path = DATA_DIR):
    """
    Create statistics about the dataset
    
    Args:
        data_dir: Root data directory
    """
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    
    stats = {
        'train': {'images': 0, 'labels': 0, 'instances': {0: 0, 1: 0, 2: 0}},
        'val': {'images': 0, 'labels': 0, 'instances': {0: 0, 1: 0, 2: 0}},
        'test': {'images': 0, 'labels': 0, 'instances': {0: 0, 1: 0, 2: 0}}
    }
    
    for split in ['train', 'val', 'test']:
        img_dir = data_dir / 'images' / split
        label_dir = data_dir / 'labels' / split
        
        if not img_dir.exists() or not label_dir.exists():
            continue
        
        # Count images
        images = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))
        stats[split]['images'] = len(images)
        
        # Count labels and instances
        labels = list(label_dir.glob('*.txt'))
        stats[split]['labels'] = len(labels)
        
        for label_file in labels:
            with open(label_file, 'r') as f:
                for line in f:
                    class_id = int(line.strip().split()[0])
                    if class_id in stats[split]['instances']:
                        stats[split]['instances'][class_id] += 1
    
    # Print statistics
    for split, data in stats.items():
        print(f"\n{split.upper()}:")
        print(f"  Images: {data['images']}")
        print(f"  Labels: {data['labels']}")
        print(f"  Class distribution:")
        for class_id, count in data['instances'].items():
            class_name = CLASS_NAMES[class_id]
            print(f"    {class_name}: {count}")
    
    # Calculate total
    total_images = sum(s['images'] for s in stats.values())
    total_instances = {
        class_id: sum(s['instances'][class_id] for s in stats.values())
        for class_id in range(3)
    }
    
    print(f"\nTOTAL:")
    print(f"  Images: {total_images}")
    print(f"  Class distribution:")
    for class_id, count in total_instances.items():
        class_name = CLASS_NAMES[class_id]
        print(f"    {class_name}: {count}")


def convert_to_yolo_format(
    annotations_file: str,
    output_dir: str,
    format_type: str = 'coco'
):
    """
    Convert annotations from other formats to YOLO format
    
    Args:
        annotations_file: Path to annotations file
        output_dir: Output directory for YOLO labels
        format_type: Annotation format ('coco', 'voc', etc.)
    """
    print("\n" + "="*60)
    print(f"CONVERTING {format_type.upper()} TO YOLO FORMAT")
    print("="*60)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if format_type == 'coco':
        print("⚠ COCO conversion not implemented yet")
        print("Please use the following format for YOLO:")
        print("  <class_id> <x_center> <y_center> <width> <height>")
        print("  All values normalized to 0-1")
    else:
        print(f"⚠ Format '{format_type}' not supported yet")


def visualize_annotations(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    num_samples: int = 10
):
    """
    Visualize random samples with annotations
    
    Args:
        images_dir: Directory containing images
        labels_dir: Directory containing labels
        output_dir: Output directory for visualizations
        num_samples: Number of samples to visualize
    """
    print("\n" + "="*60)
    print("VISUALIZING ANNOTATIONS")
    print("="*60)
    
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get all images
    images = list(images_path.glob('*.jpg')) + list(images_path.glob('*.png'))
    
    if len(images) == 0:
        print("⚠ No images found!")
        return
    
    # Sample random images
    samples = random.sample(images, min(num_samples, len(images)))
    
    colors = {
        0: (0, 255, 0),   # Green - standing
        1: (0, 165, 255), # Orange - falling
        2: (0, 0, 255)    # Red - fallen
    }
    
    for img_file in tqdm(samples, desc="Visualizing"):
        # Read image
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        
        h, w = img.shape[:2]
        
        # Read label
        label_file = labels_path / f"{img_file.stem}.txt"
        if not label_file.exists():
            continue
        
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                
                class_id = int(parts[0])
                x_center, y_center, box_w, box_h = map(float, parts[1:])
                
                # Convert to pixel coordinates
                x_center *= w
                y_center *= h
                box_w *= w
                box_h *= h
                
                x1 = int(x_center - box_w / 2)
                y1 = int(y_center - box_h / 2)
                x2 = int(x_center + box_w / 2)
                y2 = int(y_center + box_h / 2)
                
                # Draw box
                color = colors.get(class_id, (255, 255, 255))
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                
                # Draw label
                label = CLASS_NAMES[class_id]
                cv2.putText(
                    img, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )
        
        # Save visualization
        output_file = output_path / f"vis_{img_file.name}"
        cv2.imwrite(str(output_file), img)
    
    print(f"✓ Visualizations saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Prepare dataset for Fall Detection training'
    )
    parser.add_argument(
        '--action',
        type=str,
        choices=['split', 'stats', 'convert', 'visualize'],
        required=True,
        help='Action to perform'
    )
    parser.add_argument(
        '--images-dir',
        type=str,
        help='Directory containing images'
    )
    parser.add_argument(
        '--labels-dir',
        type=str,
        help='Directory containing labels'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Output directory'
    )
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.7,
        help='Training set ratio (default: 0.7)'
    )
    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.2,
        help='Validation set ratio (default: 0.2)'
    )
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=0.1,
        help='Test set ratio (default: 0.1)'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=10,
        help='Number of samples to visualize (default: 10)'
    )
    
    args = parser.parse_args()
    
    if args.action == 'split':
        if not args.images_dir or not args.labels_dir:
            print("Error: --images-dir and --labels-dir required for split action")
            return
        split_dataset(
            args.images_dir,
            args.labels_dir,
            args.train_ratio,
            args.val_ratio,
            args.test_ratio
        )
    
    elif args.action == 'stats':
        create_dataset_statistics()
    
    elif args.action == 'convert':
        if not args.images_dir or not args.output_dir:
            print("Error: --images-dir and --output-dir required for convert action")
            return
        convert_to_yolo_format(args.images_dir, args.output_dir)
    
    elif args.action == 'visualize':
        if not args.images_dir or not args.labels_dir or not args.output_dir:
            print("Error: --images-dir, --labels-dir, and --output-dir required for visualize action")
            return
        visualize_annotations(
            args.images_dir,
            args.labels_dir,
            args.output_dir,
            args.num_samples
        )


if __name__ == '__main__':
    main()
