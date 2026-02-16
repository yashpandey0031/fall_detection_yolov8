# Fall Detection ML Model using YOLOv8 & PyTorch

A real-time fall detection system using YOLOv8 and PyTorch that can detect falls in videos and live camera feeds. The model classifies human poses into three categories: **standing**, **falling**, and **fallen**.

## 🎯 Features

- **YOLOv8-based Detection**: Utilizes state-of-the-art YOLOv8 architecture for accurate fall detection
- **Three-Class Detection**:
  - 👤 Standing (safe position)
  - ⚠️ Falling (person in falling motion)
  - 🚨 Fallen (person on ground)
- **Video Processing**: Process pre-recorded videos for fall detection
- **Real-time Webcam**: Live fall detection from webcam feed
- **Alert System**: Configurable alert generation when falls are detected
- **Comprehensive Training Pipeline**: Complete scripts for data preparation and model training
- **Visualization Tools**: Annotated videos with bounding boxes and confidence scores
- **Results Export**: JSON export of all detections and fall alerts

## 📁 Project Structure

```
fall_detection_yolov8/
├── config/
│   ├── config.py           # Main configuration file
│   └── dataset.yaml        # YOLOv8 dataset configuration
├── scripts/
│   ├── prepare_data.py     # Data preparation and splitting
│   ├── train.py            # Model training script
│   └── detect.py           # Video/webcam inference script
├── utils/
│   ├── __init__.py
│   └── helpers.py          # Utility functions
├── data/                   # Dataset directory (created automatically)
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
├── models/                 # Saved models directory
├── results/                # Training and inference results
└── requirements.txt        # Python dependencies
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for training, optional for inference)
- Webcam (optional, for real-time detection)

### Setup

1. **Clone the repository**

   ```bash
   cd fall_detection_yolov8
   ```

2. **Create a virtual environment** (recommended)

   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Verify GPU availability** (optional but recommended)
   ```python
   import torch
   print(torch.cuda.is_available())  # Should print True if GPU is available
   ```

## 📊 Dataset Preparation

### Dataset Format

The model expects YOLO format annotations:

- **Images**: JPG or PNG format
- **Labels**: TXT files with the same name as images
- **Label format**: `<class_id> <x_center> <y_center> <width> <height>`
  - All values normalized to 0-1
  - class_id: 0=standing, 1=falling, 2=fallen

Example label file (`image_001.txt`):

```
1 0.512 0.634 0.245 0.512
```

### Preparing Your Dataset

1. **Organize your raw data**
   - Place all images in one directory
   - Place all corresponding label files in another directory

2. **Split dataset into train/val/test**

   ```bash
   python scripts/prepare_data.py --action split \
       --images-dir path/to/images \
       --labels-dir path/to/labels \
       --train-ratio 0.7 \
       --val-ratio 0.2 \
       --test-ratio 0.1
   ```

3. **View dataset statistics**

   ```bash
   python scripts/prepare_data.py --action stats
   ```

4. **Visualize annotations** (verify labels are correct)
   ```bash
   python scripts/prepare_data.py --action visualize \
       --images-dir data/images/train \
       --labels-dir data/labels/train \
       --output-dir data/visualizations \
       --num-samples 10
   ```

### Dataset Sources

You can use publicly available fall detection datasets:

- **UR Fall Detection Dataset**
- **Multiple Cameras Fall Dataset**
- **Le2i Fall Detection Dataset**
- Or create your own custom dataset with labeled falls

> **Note**: This project does not include a dataset. You must provide your own annotated data.

## 🎓 Training

### Basic Training

Train with default settings (YOLOv8n, 100 epochs):

```bash
python scripts/train.py --model yolov8n.pt --epochs 100 --batch-size 16
```

### Advanced Training Options

```bash
python scripts/train.py \
    --model yolov8s.pt \          # Model variant (n/s/m/l/x)
    --data config/dataset.yaml \   # Dataset config (auto-detected if not specified)
    --epochs 200 \                 # Number of epochs
    --batch-size 32 \              # Batch size
    --img-size 640 \               # Input image size
    --device 0 \                   # GPU device (0, cpu, or 0,1,2,3)
    --patience 50 \                # Early stopping patience
    --save-period 10               # Save checkpoint every N epochs
```

### Resume Training

```bash
python scripts/train.py --resume
```

### Train from Scratch (No Pretrained Weights)

```bash
python scripts/train.py --model yolov8n.pt --no-pretrained
```

### Model Variants

| Model      | Size     | Speed    | mAP     | Use Case                   |
| ---------- | -------- | -------- | ------- | -------------------------- |
| yolov8n.pt | Smallest | Fastest  | Lower   | Real-time, edge devices    |
| yolov8s.pt | Small    | Fast     | Good    | Balanced performance       |
| yolov8m.pt | Medium   | Moderate | Better  | Higher accuracy needed     |
| yolov8l.pt | Large    | Slower   | High    | Maximum accuracy           |
| yolov8x.pt | Largest  | Slowest  | Highest | Research, best performance |

### Validation Only

```bash
python scripts/train.py --validate-only models/best.pt
```

### Training Outputs

After training, results are saved to `results/fall_detection_<model>_<timestamp>/`:

- `weights/best.pt` - Best model checkpoint
- `weights/last.pt` - Last model checkpoint
- `results.csv` - Training metrics
- `results.png` - Training curves
- `confusion_matrix.png` - Confusion matrix
- `training_history.png` - Custom training plots

## 🎬 Inference

### Video Fall Detection

Detect falls in a video file:

```bash
python scripts/detect.py \
    --model models/best.pt \
    --video path/to/video.mp4 \
    --output results/output_video.mp4 \
    --display
```

### Real-time Webcam Detection

```bash
python scripts/detect.py \
    --model models/best.pt \
    --webcam \
    --camera-id 0 \
    --output results/webcam_recording.mp4
```

### Advanced Inference Options

```bash
python scripts/detect.py \
    --model models/best.pt \
    --video input_video.mp4 \
    --output output_video.mp4 \
    --conf 0.3 \                  # Confidence threshold
    --iou 0.45 \                  # IoU threshold
    --device 0 \                  # GPU device
    --display \                   # Show video while processing
    --save-detections \           # Save detections to JSON
    --alert-on-fall \             # Enable fall alerts
    --alert-duration 2.0          # Alert after 2 seconds of fall
```

### Inference Outputs

- **Annotated Video**: Video with bounding boxes and labels
- **Detections JSON**: `<video_name>_detections_<timestamp>.json`
  - Frame-by-frame detection results
- **Alerts JSON**: `<video_name>_alerts_<timestamp>.json`
  - Timestamps of detected falls

### Using the Model Programmatically

```python
from scripts.detect import FallDetector

# Initialize detector
detector = FallDetector(
    model_path='models/best.pt',
    conf_threshold=0.25,
    iou_threshold=0.45,
    device='0'
)

# Process video
detections, alerts = detector.process_video(
    video_path='input.mp4',
    output_path='output.mp4',
    display=True,
    alert_on_fall=True
)

# Check alerts
if alerts:
    print(f"⚠️ {len(alerts)} fall(s) detected!")
    for alert in alerts:
        print(f"  - Fall at {alert['time_formatted']}")
```

## ⚙️ Configuration

### Main Configuration

Edit `config/config.py` to customize:

- **Model settings**: confidence thresholds, IoU thresholds
- **Training parameters**: learning rate, batch size, epochs
- **Augmentation**: data augmentation techniques
- **Video settings**: FPS, visualization options
- **Fall detection**: alert thresholds, colors for each class

### Dataset Configuration

Edit `config/dataset.yaml`:

```yaml
path: ../data
train: images/train
val: images/val
test: images/test

names:
  0: standing
  1: falling
  2: fallen

nc: 3
```

## 📊 Performance Tips

### Training Tips

1. **Start with a pretrained model**: Use YOLOv8 pretrained weights for better results
2. **Augmentation**: Enable data augmentation for better generalization
3. **Batch size**: Use the largest batch size that fits in GPU memory
4. **Learning rate**: Default 0.01 usually works well, adjust if needed
5. **Early stopping**: Use patience parameter to stop if not improving
6. **Class balance**: Ensure balanced representation of all three classes

### Inference Tips

1. **GPU**: Use GPU for faster inference (10-100x speedup)
2. **Confidence threshold**: Adjust based on your use case
   - Lower (0.2-0.3): More detections, more false positives
   - Higher (0.5-0.7): Fewer detections, fewer false positives
3. **Model size**: Use smaller models (yolov8n) for real-time applications
4. **Input size**: Smaller input sizes (320, 416) are faster but less accurate

## 🔍 Troubleshooting

### Common Issues

**1. CUDA out of memory**

- Reduce batch size: `--batch-size 8`
- Use smaller model: `--model yolov8n.pt`
- Reduce image size: `--img-size 416`

**2. No GPU detected**

- Install CUDA-compatible PyTorch:
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
  ```
- Use CPU (slower): `--device cpu`

**3. Poor detection accuracy**

- Collect more training data
- Balance your dataset classes
- Train for more epochs
- Use larger model variant
- Adjust confidence threshold

**4. Video not opening**

- Check video codec compatibility
- Install opencv-contrib-python
- Try converting video to MP4 with H.264 codec

## 📈 Example Results

### Detection Examples

| Class       | Color  | Description                |
| ----------- | ------ | -------------------------- |
| 🟢 Standing | Green  | Person in upright position |
| 🟠 Falling  | Orange | Person actively falling    |
| 🔴 Fallen   | Red    | Person on the ground       |

### Performance Metrics

Expected metrics (depends on dataset quality):

- **mAP@0.5**: 0.85-0.95
- **Precision**: 0.80-0.90
- **Recall**: 0.80-0.90
- **Inference Speed**: 30-60 FPS (GPU), 2-5 FPS (CPU)

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- Additional fall detection datasets
- Support for more annotation formats
- Real-time alert notifications (email, SMS)
- Multi-person tracking
- Deployment options (edge devices, cloud)

## 📝 License

This project is provided as-is for educational and research purposes.

## 🙏 Acknowledgments

- **Ultralytics YOLOv8**: State-of-the-art object detection framework
- **PyTorch**: Deep learning framework
- **OpenCV**: Computer vision library

## 📧 Contact

For questions or issues, please open an issue on the project repository.

## 🔗 References

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Fall Detection Research Papers](https://scholar.google.com/scholar?q=fall+detection+deep+learning)

---

**⚠️ Important Note**: This is a research/educational project. For production fall detection systems, especially in healthcare settings, please ensure proper testing, validation, and compliance with relevant regulations.
