# Pigeon Detection System for Raspberry Pi 5

## Project Overview
Development of a real-time pigeon detection system using computer vision, optimised for deployment on Raspberry Pi 5 hardware.

## Phase 1: Requirements Analysis & Setup

### Hardware Requirements
- **Raspberry Pi 5** (8GB RAM recommended)
- **Camera Module**: Pi Camera Module v3 or USB webcam
- **Storage**: 32GB+ microSD card (Class 10 or better)
- **Power Supply**: Official Pi 5 power supply (27W USB-C)
- **Cooling**: Active cooling recommended for sustained inference

### Software Requirements
- **OS**: Raspberry Pi OS Lite (64-bit)
- **Python**: 3.9+
- **Frameworks**: TensorFlow Lite, OpenCV, or ONNX Runtime
- **Development Environment**: VS Code with Remote SSH

## Phase 2: Model Selection Strategy

### Recommended Models for Edge Deployment

1. **YOLOv8 Nano** (Primary Choice)
   - Excellent speed-accuracy trade-off
   - ~3.2M parameters
   - Can achieve 15-30 FPS on Pi 5
   - Native export to TensorFlow Lite

2. **MobileNetV3 + SSD** (Alternative)
   - Lightweight architecture
   - Good for battery-powered applications
   - 10-20 FPS expected

3. **EfficientDet-Lite0** (Accuracy-focussed)
   - Better accuracy, slower inference
   - 5-10 FPS expected

## Phase 3: Dataset Preparation

### Data Collection Strategy
```
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── annotations/
│   ├── train/
│   ├── val/
│   └── test/
└── dataset_info.yaml
```

### Data Sources
1. **Existing Datasets**
   - COCO dataset (filter bird class, manually identify pigeons)
   - Open Images Dataset V7
   - Custom scraping with appropriate licences

2. **Custom Data Collection**
   - Minimum 2000 images recommended
   - Various lighting conditions
   - Different pigeon species/colours
   - Urban and rural environments
   - Multiple angles and distances

### Annotation Tools
- **LabelImg**: Simple bounding box annotation
- **CVAT**: Web-based, team collaboration
- **Roboflow**: Automated preprocessing and augmentation

### Data Augmentation Pipeline
```python
# Augmentation techniques for training
augmentations = {
    'horizontal_flip': 0.5,
    'rotation': (-15, 15),
    'brightness': (0.8, 1.2),
    'contrast': (0.8, 1.2),
    'gaussian_noise': 0.02,
    'motion_blur': 0.1
}
```

## Phase 4: Model Training

### Training Environment Setup
```bash
# Development machine (not Pi)
pip install ultralytics opencv-python pillow numpy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### YOLOv8 Training Configuration
```yaml
# pigeon_config.yaml
path: ./dataset
train: images/train
val: images/val
test: images/test

names:
  0: pigeon

# Training hyperparameters
epochs: 100
batch: 16
imgsz: 640
patience: 20
save: True
project: pigeon_detector
```

### Training Script Structure
```python
# train_model.py
from ultralytics import YOLO
import yaml

def train_pigeon_detector():
    # Initialise model
    model = YOLO('yolov8n.pt')
    
    # Train
    results = model.train(
        data='pigeon_config.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        name='pigeon_model'
    )
    
    # Validate
    metrics = model.val()
    
    # Export for edge deployment
    model.export(format='tflite', int8=True)
```

## Phase 5: Model Optimisation for Pi 5

### Quantisation Strategy
1. **Post-training Quantisation**
   - INT8 quantisation for 4x size reduction
   - 2-3x speedup on Pi 5
   - Minimal accuracy loss (<5%)

2. **Model Pruning**
   - Remove redundant neurons
   - Target 30-50% sparsity

### Conversion Pipeline
```python
# convert_to_tflite.py
import tensorflow as tf

def convert_model(model_path, output_path):
    # Load trained model
    converter = tf.lite.TFLiteConverter.from_saved_model(model_path)
    
    # Optimisation settings
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.int8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    
    # Representative dataset for calibration
    converter.representative_dataset = representative_dataset_gen
    
    # Convert and save
    tflite_model = converter.convert()
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
```

## Phase 6: Raspberry Pi Deployment

### System Setup
```bash
# On Raspberry Pi 5
sudo apt update && sudo apt upgrade -y
sudo apt install python3-pip python3-venv libopencv-dev
sudo apt install libatlas-base-dev libopenblas-dev

# Create virtual environment
python3 -m venv pigeon_env
source pigeon_env/bin/activate

# Install dependencies
pip install tflite-runtime opencv-python numpy picamera2
```

### Inference Pipeline
```python
# pigeon_detector.py
import cv2
import numpy as np
import tflite_runtime.interpreter as tflite
from picamera2 import Picamera2
import time

class PigeonDetector:
    def __init__(self, model_path, threshold=0.5):
        # Initialise TFLite interpreter
        self.interpreter = tflite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.threshold = threshold
        
        # Initialise camera
        self.camera = Picamera2()
        config = self.camera.create_preview_configuration(
            main={"size": (640, 480)}
        )
        self.camera.configure(config)
    
    def preprocess(self, image):
        # Resize and normalise
        input_shape = self.input_details[0]['shape']
        resized = cv2.resize(image, (input_shape[1], input_shape[2]))
        normalised = resized.astype(np.uint8)
        return np.expand_dims(normalised, axis=0)
    
    def detect(self, image):
        # Preprocess
        input_data = self.preprocess(image)
        
        # Run inference
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        # Get results
        boxes = self.interpreter.get_tensor(self.output_details[0]['index'])
        classes = self.interpreter.get_tensor(self.output_details[1]['index'])
        scores = self.interpreter.get_tensor(self.output_details[2]['index'])
        
        # Filter detections
        detections = []
        for i in range(len(scores[0])):
            if scores[0][i] > self.threshold:
                detections.append({
                    'box': boxes[0][i],
                    'score': scores[0][i],
                    'class': 'pigeon'
                })
        
        return detections
    
    def run(self):
        self.camera.start()
        
        try:
            while True:
                # Capture frame
                frame = self.camera.capture_array()
                
                # Detect pigeons
                detections = self.detect(frame)
                
                # Draw bounding boxes
                for det in detections:
                    box = det['box']
                    h, w = frame.shape[:2]
                    x1 = int(box[1] * w)
                    y1 = int(box[0] * h)
                    x2 = int(box[3] * w)
                    y2 = int(box[2] * h)
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"Pigeon: {det['score']:.2f}"
                    cv2.putText(frame, label, (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Display (optional, for debugging)
                cv2.imshow('Pigeon Detector', frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        finally:
            self.camera.stop()
            cv2.destroyAllWindows()
```

## Phase 7: Performance Optimisation

### Multi-threading Architecture
```python
# optimised_detector.py
import threading
import queue

class OptimisedPigeonDetector:
    def __init__(self):
        self.frame_queue = queue.Queue(maxsize=2)
        self.result_queue = queue.Queue(maxsize=2)
        
    def capture_thread(self):
        # Continuous frame capture
        pass
    
    def inference_thread(self):
        # Process frames from queue
        pass
    
    def display_thread(self):
        # Visualise results
        pass
```

### Hardware Acceleration
- Enable GPU acceleration (if using Pi 5 with GPU support)
- Use NEON optimisations for ARM processors
- Consider Coral Edge TPU for additional acceleration

## Phase 8: Additional Features

### Counting & Tracking
```python
# Implement simple centroid tracking
class PigeonTracker:
    def __init__(self, max_disappeared=30):
        self.next_object_id = 0
        self.objects = {}
        self.disappeared = {}
        self.max_disappeared = max_disappeared
```

### Data Logging
```python
# Log detections to CSV
import csv
from datetime import datetime

def log_detection(detection_count, timestamp):
    with open('pigeon_log.csv', 'a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([timestamp, detection_count])
```

### Alert System
```python
# Send alerts when pigeons detected
def send_alert(detection_count):
    if detection_count > THRESHOLD:
        # Send notification via email/SMS
        pass
```

## Phase 9: Testing & Validation

### Performance Metrics
- **FPS**: Target 15+ frames per second
- **Accuracy**: >90% precision, >85% recall
- **Latency**: <100ms per frame
- **CPU Usage**: <70% sustained
- **Temperature**: <70°C under load

### Test Scenarios
1. Different lighting conditions (dawn, midday, dusk)
2. Weather variations (sunny, cloudy, rain)
3. Multiple pigeons in frame
4. Partial occlusions
5. Various distances (1m - 20m)
6. Motion blur handling

## Phase 10: Deployment & Maintenance

### Containerisation (Optional)
```dockerfile
# Dockerfile for Pi deployment
FROM balenalib/raspberrypi5-python:3.9

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
CMD ["python", "pigeon_detector.py"]
```

### Auto-start Configuration
```bash
# /etc/systemd/system/pigeon-detector.service
[Unit]
Description=Pigeon Detection Service
After=multi-user.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/pigeon_detector
ExecStart=/home/pi/pigeon_env/bin/python /home/pi/pigeon_detector/main.py
Restart=always

[Install]
WantedBy=multi-user.target
```

### Monitoring & Updates
- Implement remote logging (rsyslog)
- Set up VPN for remote access
- Create update mechanism for model improvements
- Monitor system health (temperature, CPU, memory)

## Timeline Estimate

| Phase | Duration | Description |
|-------|----------|-------------|
| Setup & Requirements | 1-2 days | Hardware setup, environment configuration |
| Dataset Preparation | 1-2 weeks | Collection, annotation, augmentation |
| Model Training | 3-5 days | Training, validation, iteration |
| Optimisation | 2-3 days | Quantisation, pruning, conversion |
| Pi Deployment | 2-3 days | Integration, testing on hardware |
| Feature Development | 1 week | Tracking, logging, alerts |
| Testing & Refinement | 1 week | Performance tuning, bug fixes |

**Total: 4-5 weeks** for production-ready system

## Resources & References

### Documentation
- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [TensorFlow Lite Guide](https://www.tensorflow.org/lite/guide)
- [Raspberry Pi Camera Documentation](https://www.raspberrypi.com/documentation/accessories/camera.html)

### Tutorials
- Edge AI deployment best practices
- Real-time object detection optimisation
- Raspberry Pi computer vision projects

### Community Support
- Raspberry Pi Forums
- PyImageSearch community
- TensorFlow Lite discussions

## Conclusion

This plan provides a comprehensive roadmap for developing a pigeon detection system optimised for Raspberry Pi 5. The modular approach allows for iterative development and testing, whilst the focus on edge optimisation ensures real-time performance on resource-constrained hardware.