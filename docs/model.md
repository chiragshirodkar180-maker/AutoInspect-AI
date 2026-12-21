
# AutoInspect AI - Model Documentation

## Day 9 - YOLO Environment Setup

### Environment

- Python: 3.11.9
- PyTorch: 2.16.0+cpu
- Ultralytics: 8.4.251
- Processing device: CPU

### Selected Model

- Model: YOLO11n
- Task: Object detection
- Layers: 181
- Parameters: 2624080
- Computational complexity: 6.7 GFLOPs
- Pretrained classes: 80

### First Inference Results

| Metric | Result |
|--------|--------|
| Detected object | Car |
| Detected objects | 1 |
| Confidence score | 72.24% |
| Preprocessing | 7.6 ms |
| Inference | 132.3 ms |
| Postprocessing | 8.5 ms |

### Implemented Scripts

- scripts/test_yolo_model.py
- scripts/test_yolo_inference.py

### Current Status

The pretrained model was successfully loaded and tested.

Custom vehicle damage model training has not started.

### Next Stage

Prepare the custom YOLO training configuration
using the CarDD dataset.

## Day 10 - First Custom YOLO Training

### Objective

Verify the custom vehicle damage detection
training pipeline using a small subset of CarDD.

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Model | YOLO11n |
| Training images | 64 |
| Validation images | 16 |
| Epochs | 1 |
| Batch size | 2 |
| Image size | 320 x 320 |
| Device | CPU |
| Workers | 0 |
| Random seed | 42 |
| Damage categories | 6 |

### Training Results

| Metric | Result |
|--------|--------|
| Training pipeline time | 34.53 seconds |
| Validation images | 16 |
| Validation annotations | 32 |
| Precision | 3.52% |
| Recall | 49.7% |
| mAP@50 | 1.38% |
| mAP@50-95 | 0.718% |
| Validation inference time | 48.1 ms/image |

These metrics are from the final checkpoint
validation output. The per-epoch CSV metrics
differ slightly.

### Generated Outputs

- best.pt
- last.pt
- args.yaml
- results.csv
- Confusion matrices
- Precision and recall curves
- Training batch visualizations
- Validation ground truth images
- Validation prediction images

### Model Verification

The custom model was loaded successfully.

All six vehicle damage categories were present:

- Dent
- Scratch
- Crack
- Glass shatter
- Lamp broken
- Tire flat

### Current Limitations

The model produces incorrect classifications,
overlapping bounding boxes, and false detections.

The smoke test confirms that the training
pipeline works. It does not establish reliable
damage detection performance.

### Next Stage

- Prepare full dataset training.
- Configure appropriate training hardware.
- Improve model performance.
- Evaluate using proper validation metrics.