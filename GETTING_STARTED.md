# Getting Started with Fall Detection

This guide will help you get started with the Fall Detection system step by step.

## 📋 Prerequisites Checklist

Before you begin, make sure you have:

- [ ] Python 3.8+ installed
- [ ] (Optional) NVIDIA GPU with CUDA support
- [ ] Webcam (for real-time detection)
- [ ] Fall detection dataset with annotations

## 🔧 Step 1: Installation

### 1.1 Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

### 1.2 Install Dependencies

```bash
pip install -r requirements.txt
```

### 1.3 Verify Installation

```python
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Expected output:

```
PyTorch: 2.x.x
CUDA: True  # or False if no GPU
```

## 📊 Step 2: Prepare Your Dataset

### 2.1 Dataset Structure

Your dataset should have:

- Images (JPG/PNG)
- Labels in YOLO format (TXT files)

YOLO label format:

```
<class_id> <x_center> <y_center> <width> <height>
```

Where:

- `class_id`: 0=standing, 1=falling, 2=fallen
- All coordinates are normalized (0-1)

Example: `person_001.txt`

```
0 0.512 0.634 0.245 0.512
1 0.312 0.834 0.145 0.312
```

### 2.2 Split Dataset

```bash
python scripts/prepare_data.py --action split \
    --images-dir /path/to/your/images \
    --labels-dir /path/to/your/labels \
    --train-ratio 0.7 \
    --val-ratio 0.2 \
    --test-ratio 0.1
```

This will create:

```
data/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### 2.3 Verify Dataset

```bash
# Check statistics
python scripts/prepare_data.py --action stats

# Visualize some samples
python scripts/prepare_data.py --action visualize \
    --images-dir data/images/train \
    --labels-dir data/labels/train \
    --output-dir data/visualizations \
    --num-samples 10
```

## 🎓 Step 3: Train Your Model

### 3.1 Basic Training (Quick Start)

```bash
python scripts/train.py \
    --model yolov8n.pt \
    --epochs 50 \
    --batch-size 16
```

This trains a lightweight YOLOv8n model for 50 epochs.

### 3.2 Production Training (Better Accuracy)

```bash
python scripts/train.py \
    --model yolov8s.pt \
    --epochs 200 \
    --batch-size 32 \
    --patience 50 \
    --device 0
```

### 3.3 Monitor Training

Training artifacts are saved to:

```
results/fall_detection_<model>_<timestamp>/
├── weights/
│   ├── best.pt      # Best model (use this for inference)
│   └── last.pt      # Last epoch
├── results.csv      # Metrics per epoch
├── confusion_matrix.png
└── results.png      # Training curves
```

### 3.4 Resume Training (if interrupted)

```bash
python scripts/train.py --resume
```

## 🎬 Step 4: Run Inference

### 4.1 Test on Video

```bash
python scripts/detect.py \
    --model results/fall_detection_yolov8n_<timestamp>/weights/best.pt \
    --video test_video.mp4 \
    --output results/output_video.mp4 \
    --display
```

Options:

- `--display`: Show video while processing
- `--conf 0.25`: Confidence threshold
- `--alert-on-fall`: Enable fall alerts

### 4.2 Real-time Webcam Detection

```bash
python scripts/detect.py \
    --model results/fall_detection_yolov8n_<timestamp>/weights/best.pt \
    --webcam \
    --camera-id 0 \
    --output results/webcam_recording.mp4
```

Press 'q' to quit.

### 4.3 Inference Results

Results are saved to:

```
results/
├── output_video.mp4              # Annotated video
├── <video>_detections_<timestamp>.json  # All detections
└── <video>_alerts_<timestamp>.json      # Fall alerts
```

## 🚀 Step 5: Quick Start Script

Run the interactive quick start script:

```bash
python quick_start.py
```

This provides a menu to:

1. View data preparation examples
2. View training examples
3. Run video detection
4. Run webcam detection

## 💡 Tips for Best Results

### Training Tips

1. **More Data = Better Results**
   - Aim for at least 500+ images per class
   - Include diverse scenarios (different lighting, angles, people)

2. **Balance Your Dataset**
   - Equal number of standing/falling/fallen examples
   - If imbalanced, model may be biased

3. **Data Augmentation**
   - Enabled by default in config
   - Helps model generalize better

4. **Start Small, Scale Up**
   - Start with yolov8n (fast training/testing)
   - Once satisfied, train yolov8s or yolov8m

5. **Monitor Validation Loss**
   - If training loss decreases but validation loss increases = overfitting
   - Solution: more data, stronger augmentation, early stopping

### Inference Tips

1. **Adjust Confidence Threshold**

   ```bash
   --conf 0.3  # More detections (may include false positives)
   --conf 0.5  # Fewer detections (more conservative)
   ```

2. **Alert Duration**

   ```bash
   --alert-duration 1.0  # Alert after 1 second of fall
   --alert-duration 3.0  # Alert after 3 seconds (fewer false alarms)
   ```

3. **GPU vs CPU**
   - GPU: 30-60 FPS (real-time)
   - CPU: 2-5 FPS (slow)
   - For real-time: use GPU and yolov8n

## 🔍 Troubleshooting

### Issue: CUDA out of memory

**Solution:**

```bash
python scripts/train.py --batch-size 8 --img-size 416
```

### Issue: Low accuracy

**Solutions:**

- Collect more training data
- Train for more epochs
- Use larger model (yolov8s/m)
- Check dataset quality (visualize annotations)

### Issue: False alarms in inference

**Solutions:**

- Increase confidence threshold: `--conf 0.4`
- Increase alert duration: `--alert-duration 3.0`
- Collect more diverse training data

### Issue: Webcam not opening

**Solutions:**

- Check camera ID: `--camera-id 0` (try 1, 2, etc.)
- Verify camera permissions
- Test with: `python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"`

## 📚 Next Steps

After getting started:

1. **Optimize Model**
   - Try different model variants
   - Tune hyperparameters
   - Experiment with augmentation

2. **Deploy**
   - Export to ONNX for deployment
   - Optimize for edge devices
   - Set up alert system (email, SMS)

3. **Extend**
   - Add person tracking
   - Multi-camera support
   - Integration with alert systems

## 🆘 Need Help?

- Check the main [README.md](README.md) for detailed documentation
- Review configuration in `config/config.py`
- Examine example code in `quick_start.py`

## ✅ Checklist: Am I Ready?

Before running inference:

- [ ] Dependencies installed
- [ ] Dataset prepared and split
- [ ] Model trained (best.pt exists)
- [ ] Test video or webcam available
- [ ] Understanding of confidence threshold

You're ready to detect falls! 🎉

---

**Quick Commands Reference:**

```bash
# Prepare data
python scripts/prepare_data.py --action split --images-dir data/raw_images --labels-dir data/raw_labels

# Train model
python scripts/train.py --model yolov8n.pt --epochs 100

# Detect in video
python scripts/detect.py --model results/.../weights/best.pt --video test.mp4 --output output.mp4

# Webcam detection
python scripts/detect.py --model results/.../weights/best.pt --webcam
```
