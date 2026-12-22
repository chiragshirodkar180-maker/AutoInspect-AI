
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

## Day 11 - Configurable Training and Model Evaluation

### Completed Tasks

- Created a reusable YAML training configuration.
- Implemented CPU and GPU training profiles.
- Developed a command-line training interface.
- Implemented dry-run configuration verification.
- Successfully completed CPU pilot training.
- Generated model checkpoints and evaluation metrics.
- Analyzed the normalized confusion matrix.
- Implemented controlled model comparison.
- Compared Day 10 and Day 11 model performance.

### CPU Pilot Training Configuration

| Parameter | Value |
|-----------|-------|
| Model | YOLO11n |
| Training fraction | 10% |
| Validation images | 810 |
| Epochs | 3 |
| Batch size | 2 |
| Image size | 320 x 320 |
| Device | CPU |
| Random seed | 42 |
| Training pipeline time | 560.34 seconds |
| Validation inference time | 36.4 ms/image |

### Epoch-wise Performance

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| 1 | 36.47% | 12.97% | 14.54% | 10.23% |
| 2 | 63.87% | 20.99% | 26.10% | 20.69% |
| 3 | 65.19% | 23.53% | 28.23% | 22.90% |

### Controlled Model Comparison

Both models were evaluated on the same 810
validation images using identical settings.

| Metric | Day 10 | Day 11 |
|--------|--------|--------|
| Precision | 0.67% | 65.13% |
| Recall | 13.28% | 23.40% |
| mAP50 | 0.87% | 28.16% |
| mAP50-95 | 0.35% | 22.86% |

The controlled comparison demonstrates improved
vehicle damage detection performance.

These results differ from the original training
metrics because the models were evaluated again
using a common validation configuration.

### Confusion Matrix Analysis

| Damage Category | Correctly Matched Proportion |
|-----------------|------------------------------|
| Dent | 41% |
| Scratch | 32% |
| Crack | 1% |
| Glass shatter | 98% |
| Lamp broken | 39% |
| Tire flat | 85% |

These percentages represent diagonal values from
the normalized confusion matrix and should not
be interpreted as overall model accuracy.

Glass shatter and tire flat showed stronger
recognition performance.

Crack detection requires significant improvement.

### Generated Files

- configs/training.yaml
- scripts/train_model.py
- scripts/compare_models.py
- best.pt
- last.pt
- results.csv
- model_comparison.csv
- Confusion matrices
- Validation prediction visualizations

### Current Limitations

- Only 10% of the training dataset was used.
- Training was limited to three epochs.
- Recall remains low.
- Several damage categories are misclassified.
- Full dataset training is pending.
- Independent test dataset evaluation is pending.
- GPU training configuration is prepared but untested.

### Next Stage

- Improve training dataset coverage.
- Analyze class imbalance.
- Improve damage classification performance.
- Prepare full-scale model training.
- Preserve the test dataset for final evaluation.

## Day 12 - Class-Aware Training Experiment

### Completed Tasks

- Analyzed training class imbalance.
- Generated class distribution reports.
- Implemented class-aware image sampling.
- Created a 282-image training subset.
- Added balanced_cpu training profile.
- Implemented profile-specific dataset selection.
- Completed three CPU training epochs.
- Generated overall and per-class comparison reports.
- Identified the best experimental checkpoint.

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Model | YOLO11n |
| Training images | 282 |
| Validation images | 810 |
| Epochs | 3 |
| Batch size | 2 |
| Image size | 320 x 320 |
| Device | CPU |
| Random seed | 42 |
| Training pipeline time | 543.59 seconds |

### Epoch-wise Performance

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| 1 | 30.86% | 19.43% | 13.08% | 9.08% |
| 2 | 65.71% | 23.64% | 25.69% | 19.92% |
| 3 | 45.70% | 24.86% | 26.95% | 20.47% |

### Controlled Model Comparison

| Metric | Day 10 | Day 11 | Day 12 |
|--------|--------|--------|--------|
| Precision | 0.67% | 65.13% | 45.62% |
| Recall | 13.28% | 23.40% | 24.86% |
| mAP50 | 0.87% | 28.16% | 26.89% |
| mAP50-95 | 0.35% | 22.86% | 20.40% |

All three model checkpoints were evaluated
using identical validation settings.

### Per-Class AP50-95 Comparison

| Category | Day 11 | Day 12 |
|----------|--------|--------|
| Dent | 0.8824% | 0.9245% |
| Scratch | 0.6727% | 0.4623% |
| Crack | 0.0070% | 0.2060% |
| Glass shatter | 66.7758% | 50.2231% |
| Lamp broken | 15.7403% | 14.7333% |
| Tire flat | 53.0987% | 55.8322% |

### Model Selection

The Day 11 CPU pilot model remains the best
overall experimental checkpoint based on
validation mAP50-95.

The Day 12 model produced slightly higher
recall and improved dent, crack and tire flat
AP scores, but lower overall mAP.

Both checkpoints are retained.

### Current Limitations

- Crack detection performance remains very low.
- Scratch and dent detection require improvement.
- Training was limited to three epochs.
- Full dataset training is pending.
- Independent test evaluation is pending.

### Next Stage

- Improve training dataset coverage.
- Investigate small damage detection.
- Evaluate higher input resolutions.
- Prepare full dataset training.
- Continue controlled model optimization.