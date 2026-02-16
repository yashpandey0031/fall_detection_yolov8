"""
Test Installation Script

This script checks if all dependencies are installed correctly
and the system is ready for fall detection.
"""

import sys
from pathlib import Path


def print_section(title):
    """Print section header"""
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)


def check_python_version():
    """Check Python version"""
    print_section("Python Version")
    version = sys.version_info
    print(f"Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 8:
        print("✓ Python version is compatible")
        return True
    else:
        print("✗ Python 3.8+ required")
        return False


def check_dependencies():
    """Check if all required packages are installed"""
    print_section("Dependencies Check")
    
    dependencies = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'ultralytics': 'Ultralytics (YOLOv8)',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'matplotlib': 'Matplotlib',
        'tqdm': 'TQDM',
        'PIL': 'Pillow'
    }
    
    all_installed = True
    
    for package, name in dependencies.items():
        try:
            __import__(package)
            print(f"✓ {name:30s} installed")
        except ImportError:
            print(f"✗ {name:30s} NOT installed")
            all_installed = False
    
    return all_installed


def check_pytorch_gpu():
    """Check PyTorch GPU availability"""
    print_section("GPU Check")
    
    try:
        import torch
        
        print(f"PyTorch version: {torch.__version__}")
        
        if torch.cuda.is_available():
            print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  Number of GPUs: {torch.cuda.device_count()}")
            
            # Test GPU
            x = torch.randn(100, 100).cuda()
            y = x @ x
            print(f"✓ GPU test successful")
            return True
        else:
            print("⚠ CUDA not available (will use CPU)")
            print("  Note: Training will be much slower on CPU")
            return False
            
    except Exception as e:
        print(f"✗ Error checking GPU: {e}")
        return False


def check_opencv():
    """Check OpenCV installation"""
    print_section("OpenCV Check")
    
    try:
        import cv2
        print(f"OpenCV version: {cv2.__version__}")
        
        # Test video capture
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("✓ Webcam accessible")
            cap.release()
        else:
            print("⚠ Webcam not accessible")
        
        return True
        
    except Exception as e:
        print(f"✗ Error with OpenCV: {e}")
        return False


def check_yolov8():
    """Check YOLOv8 installation"""
    print_section("YOLOv8 Check")
    
    try:
        from ultralytics import YOLO
        print(f"✓ Ultralytics YOLOv8 installed")
        
        # Try to load a model
        try:
            model = YOLO('yolov8n.pt')
            print(f"✓ YOLOv8n model loaded successfully")
            return True
        except Exception as e:
            print(f"⚠ Could not load model (will download on first use)")
            return True
            
    except Exception as e:
        print(f"✗ Error with YOLOv8: {e}")
        return False


def check_project_structure():
    """Check project directory structure"""
    print_section("Project Structure Check")
    
    project_root = Path(__file__).parent
    
    required_dirs = [
        'config',
        'scripts',
        'utils',
        'data',
        'models',
        'results'
    ]
    
    required_files = [
        'requirements.txt',
        'README.md',
        'config/config.py',
        'config/dataset.yaml',
        'scripts/train.py',
        'scripts/detect.py',
        'scripts/prepare_data.py'
    ]
    
    all_exists = True
    
    print("\nDirectories:")
    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists():
            print(f"✓ {dir_name}/")
        else:
            print(f"✗ {dir_name}/ NOT found")
            all_exists = False
    
    print("\nFiles:")
    for file_name in required_files:
        file_path = project_root / file_name
        if file_path.exists():
            print(f"✓ {file_name}")
        else:
            print(f"✗ {file_name} NOT found")
            all_exists = False
    
    return all_exists


def check_dataset():
    """Check if dataset is prepared"""
    print_section("Dataset Check")
    
    project_root = Path(__file__).parent
    data_dir = project_root / "data"
    
    train_images = data_dir / "images" / "train"
    val_images = data_dir / "images" / "val"
    train_labels = data_dir / "labels" / "train"
    val_labels = data_dir / "labels" / "val"
    
    if not train_images.exists():
        print("⚠ Training images not found")
        print(f"  Expected: {train_images}")
        print("\n💡 Prepare your dataset using:")
        print("  python scripts/prepare_data.py --action split \\")
        print("      --images-dir path/to/images \\")
        print("      --labels-dir path/to/labels")
        return False
    
    # Count files
    train_imgs = list(train_images.glob("*.jpg")) + list(train_images.glob("*.png"))
    val_imgs = list(val_images.glob("*.jpg")) + list(val_images.glob("*.png"))
    train_lbls = list(train_labels.glob("*.txt"))
    val_lbls = list(val_labels.glob("*.txt"))
    
    print(f"Training images: {len(train_imgs)}")
    print(f"Training labels: {len(train_lbls)}")
    print(f"Validation images: {len(val_imgs)}")
    print(f"Validation labels: {len(val_lbls)}")
    
    if len(train_imgs) == 0:
        print("⚠ No training images found")
        return False
    
    if len(val_imgs) == 0:
        print("⚠ No validation images found")
        return False
    
    print("✓ Dataset prepared")
    return True


def main():
    """Run all checks"""
    print("\n" + "="*60)
    print(" "*15 + "INSTALLATION TEST")
    print("="*60)
    
    results = {
        'Python Version': check_python_version(),
        'Dependencies': check_dependencies(),
        'PyTorch GPU': check_pytorch_gpu(),
        'OpenCV': check_opencv(),
        'YOLOv8': check_yolov8(),
        'Project Structure': check_project_structure(),
        'Dataset': check_dataset()
    }
    
    # Summary
    print_section("Summary")
    
    for check, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{check:25s}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "="*60)
    if all_passed:
        print("✓ All checks passed! System is ready.")
        print("\n💡 Next steps:")
        print("  1. Prepare your dataset (if not done)")
        print("  2. Train a model: python scripts/train.py")
        print("  3. Run inference: python scripts/detect.py")
    else:
        print("⚠ Some checks failed. Please fix the issues above.")
        
        if not results['Dependencies']:
            print("\n💡 Install dependencies:")
            print("  pip install -r requirements.txt")
        
        if not results['Dataset']:
            print("\n💡 Prepare dataset:")
            print("  python scripts/prepare_data.py --action split \\")
            print("      --images-dir path/to/images \\")
            print("      --labels-dir path/to/labels")
    
    print("="*60)
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
