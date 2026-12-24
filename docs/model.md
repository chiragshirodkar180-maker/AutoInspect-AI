# AutoInspect AI - Model Documentation

## Model Development Overview

- Project: AutoInspect AI
- Task: Vehicle damage object detection
- Development stage: Day 15 / 90
- Development history: Day 1 to Day 15
- Dataset: Car Damage Detection Dataset (CarDD)
- Model family: YOLO11
- Selected architecture: YOLO11n
- Custom damage classes: 6
- Current experimental training device: CPU
- Full-dataset training and independent test evaluation: Pending

The development history below records model preparation,
training and evaluation milestones. The status and next
stage statements within each day describe the project
at that historical stage. The final status section
describes the current state through Day 15.

## Day 1 - Development Environment Setup

- Configured Python 3.11.9 and Visual Studio Code.
- Created an isolated Python virtual environment.
- Initialized the Git repository and GitHub project.
- Verified the initial Python program.

This established the development environment for
future machine learning integration.

## Day 2 - Modular Architecture and Dependencies

- Established the modular Python application structure.
- Installed and verified the initial application
  and computer vision dependencies.
- Created requirements.txt for dependency tracking.
- Established separate locations for uploaded
  images, processed images and application services.

The model and service architecture was prepared
for later integration. No YOLO model was trained.

## Day 3 - Basic Image Preprocessing

Implemented a reusable ImageProcessor class in:

```text
app/services/image_processor.py
```

The service loads images, checks readability,
resizes samples and converts images to grayscale.

The sample image was resized from 800 x 600 pixels
to 640 x 480 pixels.

This work established image processing functionality.
It did not establish a trained detection model.

## Day 4 - Image Enhancement

Implemented a reusable ImageEnhancer class in:

```text
app/services/image_enhancer.py
```

The enhancement experiments included Gaussian
smoothing, grayscale conversion, Canny edge detection,
CLAHE, and brightness and contrast adjustment.

Six enhanced sample images were generated.

These techniques were investigated independently.
No controlled evidence yet establishes that the
enhanced images improve YOLO detection performance.

## Day 5 - Image Validation and Automated Pipeline

Integrated image validation, preprocessing and
enhancement into a reusable processing pipeline.

Implemented modules:

- app/services/image_validator.py
- app/services/image_pipeline.py

The pipeline verifies input files before processing.
Each successful sample run generates two basic
processed images and six enhanced images.

This application pipeline is separate from the
standard YOLO training preprocessing pipeline.

## Day 6 - Dataset Collection and Analysis

Collected and analyzed the labeled CarDD dataset.

| Split | Images | Annotations |
|-------|--------|-------------|
| Training | 2816 | 6211 |
| Validation | 810 | 1744 |
| Testing | 374 | 785 |
| Total | 4000 | 8740 |

The dataset contains six damage categories.
The original splits were preserved.

Analysis script:

```text
scripts/analyze_dataset.py
```

## Day 7 - Dataset Validation and YOLO Conversion

Validated the original COCO annotations and
converted them into normalized YOLO bounding boxes.

- Images: 4000
- Annotations: 8740
- YOLO label files: 4000
- Damage categories: 6
- Detected validation and conversion verification errors: 0

Implemented scripts:

- scripts/validate_dataset.py
- scripts/convert_coco_to_yolo.py
- scripts/verify_yolo_dataset.py
- scripts/create_dataset_config.py

The converted dataset and data.yaml were prepared
for custom object detection training.

## Day 8 - Bounding Box Visualization

Visualized the YOLO ground truth annotations
to perform an initial visual review.

| Split | Visualized Samples |
|-------|--------------------|
| Training | 5 |
| Validation | 3 |
| Testing | 5 |
| Total | 13 |

Implemented scripts:

- scripts/visualize_annotations.py
- scripts/visualize_dataset_samples.py
- scripts/create_annotation_summary.py

The displayed boxes represented dataset labels,
not predictions from a trained damage detector.

Detailed dataset preparation and annotation analysis
are documented in docs/dataset.md.

---

## Day 9 - YOLO Environment Setup

### Environment

- Python: 3.11.9
- PyTorch: 2.16.0+cpu
- Ultralytics: 8.4.251
- Processing device: CPU
- TorchVision: 0.29.2+cpu
- CUDA available: No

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

### Recorded Inference Output

```text
data/processed/predictions/first_prediction.jpg
```

The PyTorch DLL import issue was resolved using the
Microsoft Visual C++ x64 runtime. CPU package
dependencies and model loading were verified.

The first prediction detected a general car object.
The confidence score is not custom damage detection
accuracy.

### Current Status

The pretrained model was successfully loaded and tested.

Custom vehicle damage model training has not started.

### Next Stage

Prepare the custom YOLO training configuration
using the CarDD dataset.

---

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

---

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

---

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

---

## Day 13 - Bounding Box Analysis and Input Resolution Evaluation

### Objectives

Investigate whether small and thin damage
annotations may contribute to the weak
detection performance of dents, scratches
and cracks.

Evaluate the effect of different input
resolutions on the same experimental model
checkpoint before planning new training runs.

### Completed Tasks

- Analyzed the complete training and validation
  bounding box annotations.
- Calculated bounding box dimensions and areas.
- Estimated bounding box sizes at 320, 480
  and 640 pixel input resolutions.
- Analyzed small and thin vehicle damage regions.
- Generated class-wise statistics and visualizations.
- Implemented controlled input resolution evaluation.
- Evaluated the Day 11 checkpoint at three resolutions.
- Compared overall metrics and per-class AP.
- Compared inference time and evaluation duration.
- Identified the best evaluated resolution by mAP50-95.

### Dataset Analysis Coverage

| Split | Images | Annotations |
|-------|--------|-------------|
| Training | 2816 | 6211 |
| Validation | 810 | 1744 |
| Total | 3626 | 7955 |

All six damage categories were included.

The 374-image reserved test split was excluded
from the Day 13 analysis and evaluation.

### Diagnostic Bounding Box Criteria

| Criterion | Definition |
|-----------|------------|
| Small bounding box | Projected area below 1024 square pixels |
| Thin bounding box | Shorter projected side below 16 pixels |

Projected dimensions were estimated using
aspect-ratio-preserving resize scaling.

These project-specific thresholds identify
potentially difficult damage regions. They do
not represent physical damage severity or
official COCO evaluation size categories.

### Crack Annotation Size Analysis

| Split | Resolution | Annotations | Small Boxes | Thin Boxes |
|-------|------------|-------------|-------------|------------|
| Training | 320 | 651 | 60.37% | 41.94% |
| Training | 480 | 651 | 39.78% | 28.26% |
| Training | 640 | 651 | 25.50% | 18.13% |
| Validation | 320 | 177 | 55.37% | 46.89% |
| Validation | 480 | 177 | 42.37% | 31.07% |
| Validation | 640 | 177 | 30.51% | 18.64% |

Cracks contain a high proportion of small
and thin bounding boxes, particularly when
images are resized to 320 pixels.

Increasing the input resolution increases
the projected pixel dimensions of damage
annotations. However, larger projected boxes
alone do not guarantee improved detection.

Detailed bounding box calculations and
statistical analysis are recorded in
docs/dataset.md.

### Controlled Evaluation Configuration

| Parameter | Value |
|-----------|-------|
| Model | YOLO11n |
| Checkpoint | Day 11 CPU pilot best.pt |
| Original training resolution | 320 |
| Evaluation split | Original validation split |
| Validation images | 810 |
| Validation annotations | 1744 |
| Damage categories | 6 |
| Processing device | CPU |
| Evaluated input resolutions | 320, 480, 640 |
| Additional model training | No |

Checkpoint:

```text
data/processed/training/cpu_pilot/weights/best.pt
```

The same saved weights and validation data
were used for all three evaluations.
Input resolution was the intended changed
evaluation parameter.

The resolution represents the requested
inference image size. Actual input tensor
dimensions can depend on aspect ratio and
padding.

No weights were updated during this experiment.

### Overall Resolution Comparison

| Resolution | Precision | Recall | mAP50 | mAP50-95 |
|------------|-----------|--------|-------|----------|
| 320 | 65.13% | 23.40% | 28.16% | 22.86% |
| 480 | 82.66% | 25.10% | 27.83% | 21.24% |
| 640 | 78.54% | 23.31% | 20.70% | 13.54% |

### Inference Performance Comparison

| Resolution | Inference Time (ms/image) | Total Evaluation Time (seconds) |
|------------|---------------------------|---------------------------------|
| 320 | 42.94 | 70.50 |
| 480 | 74.62 | 97.54 |
| 640 | 118.61 | 146.27 |

Inference time measures the reported model
forward-pass time per image. Total evaluation
time measures the complete evaluation run
and includes additional processing.

The measurements describe this CPU environment
and are not guaranteed timings on other hardware.

### Per-Class AP50-95 Resolution Comparison

| Category | 320 | 480 | 640 |
|----------|-----|-----|-----|
| Dent | 0.8824% | 0.6003% | 0.2671% |
| Scratch | 0.6727% | 0.3047% | 0.2004% |
| Crack | 0.0070% | 0.0042% | 0.0067% |
| Glass shatter | 66.7758% | 57.0971% | 32.5785% |
| Lamp broken | 15.7403% | 14.2810% | 9.7931% |
| Tire flat | 53.0987% | 55.1474% | 38.4151% |

These values represent per-category AP averaged
over the evaluated IoU thresholds from 0.50
to 0.95. They are not classification accuracy
or individual prediction confidence.

### Observations

#### 320-Pixel Resolution

- Achieved the highest overall mAP50: 28.16%.
- Achieved the highest overall mAP50-95: 22.86%.
- Achieved the lowest inference time: 42.94 ms/image.
- Remains the best evaluated general-purpose
  resolution for the current experimental checkpoint.

#### 480-Pixel Resolution

- Achieved the highest precision: 82.66%.
- Achieved the highest recall: 25.10%.
- Improved tire flat AP50-95 to 55.15%.
- Produced lower overall mAP50-95 than 320 pixels.
- Required more inference time.

#### 640-Pixel Resolution

- Increased projected damage bounding box sizes.
- Produced the lowest overall mAP50-95: 13.54%.
- Required approximately 2.76 times the reported
  inference time of the 320-pixel evaluation.
- Did not improve crack detection.

### Key Findings

The geometric analysis indicates that many crack
annotations occupy very small or thin pixel regions
at lower input resolutions.

Despite the increased projected damage sizes,
higher inference resolution did not improve the
overall mAP of the existing Day 11 checkpoint.

The Day 11 model was trained at 320 pixels using
only a limited training subset and three epochs.
Its behavior at higher input resolutions may
differ from a model trained specifically at
480 or 640 pixels.

The experiment therefore does not establish
that higher-resolution training is ineffective.
A separate controlled training experiment is
needed to evaluate that possibility.

Other possible factors affecting detection
performance include limited training duration,
dataset representation, feature scale, visual
complexity and annotation quality.

### Implemented Scripts

- scripts/analyze_bounding_boxes.py
- scripts/visualize_bounding_box_analysis.py
- scripts/evaluate_input_resolution.py

### Generated Analysis Reports and Visualizations

```text
data/processed/analysis/
    bounding_box_details.csv
    bounding_box_summary.csv
    bounding_box_resolution_comparison.png
    bounding_box_class_comparison.png
    bounding_box_area_distribution.png
```

### Generated Evaluation Reports

```text
data/processed/evaluation/
    resolution_comparison.csv
    resolution_per_class_comparison.csv
```

### Dependency Update

Matplotlib 3.11.2 was installed and verified for
statistical visualization.

### Current Model Selection

The Day 11 CPU pilot checkpoint remains the
best overall experimental model based on
controlled validation mAP50-95.

| Parameter | Selected Value |
|-----------|----------------|
| Model | YOLO11n |
| Checkpoint | Day 11 cpu_pilot best.pt |
| Evaluated input resolution | 320 |
| Validation precision | 65.13% |
| Validation recall | 23.40% |
| Validation mAP50 | 28.16% |
| Validation mAP50-95 | 22.86% |
| Reported inference time | 42.94 ms/image |

This selection is for continued development
and comparison, not production deployment.

---

## Day 14 - Model Detection Error Analysis and Visualization

### Objectives

- Identify the experimental model's most frequent failure modes.
- Analyze false positives and false negatives per damage class.
- Investigate incorrectly classified and poorly localized boxes.
- Inspect diagnostic error examples.
- Establish evidence for future model optimization.

### Completed Tasks

- Verified the Day 11 checkpoint and full validation dataset.
- Implemented analyze_detection_errors.py.
- Evaluated all 810 original validation images on CPU.
- Generated overall, class-wise, per-image and event-level CSV reports.
- Generated 18 annotated error example images.
- Implemented visualize_detection_errors.py.
- Generated five statistical visualization charts.
- Identified the main class-wise detection failure patterns.

### Evaluation Configuration

| Parameter | Value |
|-----------|-------|
| Checkpoint | Day 11 cpu_pilot best.pt |
| Checkpoint training resolution | 320 |
| Evaluation input size | 320 |
| Device | CPU |
| Split | Original validation |
| Validation images | 810 |
| Ground truths | 1744 |
| Minimum detection confidence | 0.25 |
| Correct-match IoU threshold | 0.50 |
| Lower localization diagnostic IoU | 0.10 |
| NMS IoU threshold | 0.70 |
| Maximum detections per image | 300 |
| Additional training | No |


The evaluated checkpoint remains:

```text
data/processed/training/cpu_pilot/weights/best.pt
```

The reserved test split was not used. The training dataset,
validation labels and model weights were not modified.

### Diagnostic Matching Method

Predicted bounding boxes are obtained in original-image
pixel coordinates. YOLO ground-truth labels are converted
from normalized center, width and height coordinates to
pixel-coordinate corner boxes.

The diagnostic matcher processes predictions in descending
confidence order and assigns each prediction and ground
truth to at most one event.

1. Correct-class matches with IoU at least 0.50 are paired
   first as true positives.
2. Remaining pairs with a different class and IoU at least
   0.50 are classified as classification errors.
3. Remaining same-class pairs with IoU from 0.10 up to
   (but not including) 0.50 are localization errors.
4. Remaining different-class pairs in the same overlap
   interval are combined classification/localization errors.
5. Leftover predictions with overlap of at least 0.50 with
   any ground truth are extra overlapping predictions.
6. Other leftover predictions are unmatched predictions.
7. Remaining unpaired annotations are missed ground truths.

For each pairing stage the highest-IoU available ground
truth is selected. This is a deterministic, greedy
diagnostic assignment, not the official Ultralytics mAP
evaluation. Event labels depend on this matching order
and the selected thresholds.

An unmatched annotation does not necessarily mean there
was no nearby prediction: predictions may have been
filtered or paired elsewhere.

Precision = TP / (TP + FP)
Recall = TP / (TP + FN)

These fixed-threshold precision and recall values should
not be directly compared as if they were the Day 11-13
official validation precision/recall results.


### Overall Detection Results

| Metric | Result |
|--------|--------|
| Validation images | 810 |
| Ground-truth annotations | 1744 |
| Model predictions | 684 |
| True positives | 195 |
| False positives | 489 |
| False negatives | 1549 |
| Precision | 28.5088% |
| Recall | 11.1812% |
| Total diagnostic evaluation duration | 73.84 seconds |


### Error Event Distribution

| Diagnostic Event | Count |
|------------------|-------|
| Classification error | 89 |
| Localization error | 11 |
| Classification and localization error | 195 |
| Extra overlapping prediction | 35 |
| Unmatched prediction | 159 |
| Missed ground truth | 1254 |

The 295 paired classification/localization error events
each contribute one false positive and one false negative.
The remaining 194 prediction-only events contribute false
positives, and 1254 unmatched ground truths contribute
false negatives.

Counts reconcile as follows:

- Ground truths: 195 + 1549 = 1744.
- Predictions: 195 + 489 = 684.
- False positives: 89 + 11 + 195 + 35 + 159 = 489.
- False negatives: 89 + 11 + 195 + 1254 = 1549.


### Class-wise Detection Results

| Category | Ground Truth | Predictions | TP | FP | FN | Precision | Recall |
|----------|--------------|-------------|----|----|----|-----------|--------|
| Dent | 501 | 14 | 1 | 13 | 500 | 7.1429% | 0.1996% |
| Scratch | 728 | 14 | 1 | 13 | 727 | 7.1429% | 0.1374% |
| Crack | 177 | 0 | 0 | 0 | 177 | N/A* | 0.0000% |
| Glass shatter | 135 | 429 | 125 | 304 | 10 | 29.1375% | 92.5926% |
| Lamp broken | 141 | 59 | 21 | 38 | 120 | 35.5932% | 14.8936% |
| Tire flat | 62 | 168 | 47 | 121 | 15 | 27.9762% | 75.8065% |
| Total | 1744 | 684 | 195 | 489 | 1549 | 28.5088% | 11.1812% |

* Crack precision is mathematically undefined because no crack
  predictions survived the selected confidence threshold. The
  diagnostic CSV records 0.0 by convention. Recall is zero.
The total precision and recall use pooled detection counts,
not an arithmetic average of class-wise percentages.


### Findings and Interpretation

- The model produced only one correctly matched dent
  and one correctly matched scratch.
- No crack prediction survived the 0.25 confidence
  threshold, despite 177 crack annotations.
- Across dent, scratch and crack, only 2 of 1406 ground
  truths were correctly detected (0.142% pooled recall).
- Glass shatter and tire flat account for 597 of 684
  predictions (87.28%) but only 197 of 1744 ground-truth
  annotations (11.30%).
- Glass shatter recall was 92.59%, but its 429 predictions
  included 304 false positives.
- Tire flat recall was 75.81%, but 121 of its 168
  predictions were false positives.
- Overall 1549 of 1744 ground truths were not correctly
  detected (88.82%); 1254 were unmatched by the diagnostic
  pairing process.
- The current checkpoint is strongly skewed toward glass
  shatter and tire flat at the selected settings.

These results establish the observed failure pattern,
not its exclusive cause. Possible factors include
confidence calibration, the limited training subset and
duration, annotation box sizes, feature scale and image
complexity. Lower confidence thresholds may reveal some
currently suppressed detections but may also increase
false positives. A controlled threshold experiment and
further training experiments are needed.


### Implemented Scripts and Reproduction Commands

```powershell
python scripts/analyze_detection_errors.py --limit 10
python scripts/analyze_detection_errors.py
python scripts/visualize_detection_errors.py
```

The optional limited run is a smoke test and is saved
separately. The full run creates day14_errors. Repeated
runs use a timestamped directory instead of overwriting
existing diagnostic reports. The visualization script
accepts --run-dir to select a particular run.

### Generated Reports and Visualizations

```text
data/processed/evaluation/day14_errors/
    diagnostic_settings.json
    overall_error_summary.csv
    per_class_error_summary.csv
    image_error_summary.csv
    detection_errors.csv
    error_examples/
    charts/
        class_precision_recall.png
        class_detection_counts.png
        error_distribution.png
        missed_damage_percentage.png
        ground_truth_vs_predictions.png
```

Eighteen annotated error example images were generated,
three for each of the six error event categories. Green
boxes represent the relevant ground-truth annotation;
red boxes represent the prediction. Examples are selected
from the encountered events, not a random or exhaustive
sample.

Five statistical charts were generated from the CSV
reports. The visualization script verifies that the class
counts reconcile with the overall totals before plotting.
It does not perform inference or update model weights.


### Model Selection After Day 14

No new checkpoint was trained. The Day 11 CPU pilot
checkpoint remains the current experimental baseline
based on its best controlled validation mAP50-95
(22.86%) at 320 pixels.

Day 14's diagnostic recall of 11.18% and precision
of 28.51% demonstrate the baseline's limitations
at the chosen fixed confidence and IoU settings.

The detector is not suitable for unattended real-world
damage inspection. Future experiments should retain
the same validation split and keep the test dataset
reserved until final evaluation.

---

## Day 15 - Confidence Threshold Evaluation and Visualization

### Objectives

- Identify the precision-recall trade-off at different confidence thresholds.
- Compare pooled diagnostic F1 and weak-class recall.
- Determine whether lower-confidence predictions recover missed damage.
- Preserve the validation split, checkpoint and matching configuration.

### Evaluation Configuration

| Parameter | Value |
|-----------|-------|
| Checkpoint | Day 11 CPU pilot best.pt |
| Dataset split | Original validation |
| Images | 810 |
| Ground truths | 1744 |
| Input size | 320 pixels |
| Device | CPU |
| Confidence thresholds | 0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50 |
| Minimum inference confidence | 0.01 |
| Correct-match IoU | 0.50 |
| Lower localization diagnostic IoU | 0.10 |
| NMS IoU | 0.70 |
| Maximum detections per image | 300 |
| Full sweep elapsed time | 79.57 seconds |
| New training | None |
| Day 14 baseline check | Match |

The unchanged checkpoint is stored at:

```text
data/processed/training/cpu_pilot/weights/best.pt
```

### Diagnostic Method

The same Day 14 class-aware, one-to-one diagnostic matcher
was reused. A single CPU inference pass for each validation
image was performed at the lowest confidence threshold (0.01).
Retained post-NMS predictions were filtered at each higher
confidence setting and matched again to the ground truths.

The 0.25 threshold reproduced Day 14's prediction, TP, FP
and FN counts, confirming the saved baseline consistency
check for these settings.

Pooled precision = TP / (TP + FP).

Pooled recall = TP / (TP + FN).

Pooled F1 = 2TP / (2TP + FP + FN).

Pooled weak-class recall = correctly matched dents,
scratches and cracks divided by their combined 1406
validation annotations. Zero denominators are represented
as zero by convention.

All metrics in this experiment are fixed-threshold
diagnostics; they are not official AP or mAP. The NMS and
maximum-detection settings can limit the available
low-confidence predictions. The experiment did not
re-run inference independently at each higher threshold.

### Complete Threshold Sweep

| Confidence | Predictions | TP | FP | FN | Precision | Recall | Pooled F1 |
|------------|-------------|----|----|----|-----------|--------|-----------|
| 0.01 | 20028 | 640 | 19388 | 1104 | 3.20% | 36.70% | 5.88% |
| 0.05 | 3062 | 313 | 2749 | 1431 | 10.22% | 17.95% | 13.03% |
| 0.10 | 1461 | 240 | 1221 | 1504 | 16.43% | 13.76% | 14.98% |
| 0.15 | 1001 | 215 | 786 | 1529 | 21.48% | 12.33% | 15.66% |
| 0.20 | 804 | 203 | 601 | 1541 | 25.25% | 11.64% | 15.93% |
| 0.25 | 684 | 195 | 489 | 1549 | 28.51% | 11.18% | 16.06% |
| 0.35 | 544 | 188 | 356 | 1556 | 34.56% | 10.78% | 16.43% |
| 0.50 | 434 | 181 | 253 | 1563 | 41.71% | 10.38% | 16.62% |

### Baseline and Best Tested Threshold Comparison

| Metric | Day 14 baseline (0.25) | Best tested pooled F1 (0.50) |
|--------|------------------------|-------------------------------|
| Predictions | 684 | 434 |
| True positives | 195 | 181 |
| False positives | 489 | 253 |
| False negatives | 1549 | 1563 |
| Precision | 28.51% | 41.71% |
| Recall | 11.18% | 10.38% |
| Pooled F1 | 16.06% | 16.62% |
| Pooled weak-class recall | 0.14% | 0.14% |

Moving from 0.25 to 0.50 reduced false positives by 236
(48.26%) and increased precision by 13.20 percentage points.
It also removed 14 true-positive detections, increased false
negatives by 14 and reduced recall by 0.80 percentage points.
Pooled F1 increased by 0.56 percentage points.

### Per-Class Recall Across Thresholds

| Damage category | Ground truths | 0.01 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.35 | 0.50 |
|-----------------|---------------|------|------|------|------|------|------|------|------|
| Dent | 501 | 40.72% | 10.78% | 3.99% | 1.60% | 0.60% | 0.20% | 0.20% | 0.20% |
| Scratch | 728 | 20.88% | 2.61% | 0.41% | 0.14% | 0.14% | 0.14% | 0.14% | 0.14% |
| Crack | 177 | 1.13% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Glass shatter | 135 | 98.52% | 95.56% | 94.81% | 93.33% | 92.59% | 92.59% | 91.11% | 90.37% |
| Lamp broken | 141 | 67.38% | 43.26% | 28.37% | 22.70% | 18.44% | 14.89% | 12.06% | 8.51% |
| Tire flat | 62 | 87.10% | 80.65% | 79.03% | 77.42% | 77.42% | 75.81% | 74.19% | 72.58% |

### Pooled Weak-Class Recall

| Confidence | Correct weak-class matches | Pooled weak-class recall |
|------------|----------------------------|--------------------------|
| 0.01 | 358 / 1406 | 25.46% |
| 0.05 | 73 / 1406 | 5.19% |
| 0.10 | 23 / 1406 | 1.64% |
| 0.15 | 9 / 1406 | 0.64% |
| 0.20 | 4 / 1406 | 0.28% |
| 0.25 | 2 / 1406 | 0.14% |
| 0.35 | 2 / 1406 | 0.14% |
| 0.50 | 2 / 1406 | 0.14% |

### Findings and Model Selection

- At 0.01, overall recall was highest among the tested settings
  (36.70%), but precision was only 3.20%, with 19388 false
  positives.
- Dent and scratch recall were 40.72% and 20.88% at 0.01,
  respectively. At 0.50 they fell to 0.20% and 0.14%.
- Only 2 of 177 crack annotations were matched even at
  0.01; no crack annotations were correctly matched at
  any tested threshold from 0.05 onward.
- At 0.50, glass shatter recall was 90.37% and tire flat
  recall was 72.58%; this does not imply high precision
  or overall accuracy for those classes.
- At 0.50, only 2 of 1406 combined weak-class annotations
  were correctly matched.
- Threshold tuning alone is insufficient to resolve the
  weak-class detection failures. Training coverage, model
  feature learning and small/thin damage detection need
  further investigation.

The best tested pooled F1 was 16.62% at confidence 0.50.
This is an experimental validation operating point, not a
globally optimal threshold or production deployment setting.
Higher thresholds above 0.50 were not tested. The selected
checkpoint has not changed, and no new mAP result was
established. Independent test evaluation remains pending.

The Day 11 CPU pilot checkpoint at 320 pixels remains
the best experimental checkpoint by the earlier controlled
validation mAP50-95 comparison (22.86%).

### Implemented Scripts and Reproduction Commands

- scripts/evaluate_confidence_thresholds.py
- scripts/visualize_confidence_thresholds.py

```powershell
python scripts/evaluate_confidence_thresholds.py --limit 10
python scripts/evaluate_confidence_thresholds.py
python scripts/visualize_confidence_thresholds.py
```

The first command is an optional ten-image smoke check.
The second evaluates the full original validation split;
the third visualizes the saved full-run reports. Existing
evaluation run directories are preserved. Repeated runs
create timestamped directories; pass --run-dir to the
visualization script to select the actual run directory.

### Generated Reports and Visualizations

```text
data/processed/evaluation/day15_confidence/
    confidence_threshold_summary.csv
    per_class_confidence_summary.csv
    confidence_experiment_settings.json
    charts/
        confidence_threshold_metrics.png
        confidence_detection_counts.png
        confidence_precision_recall_tradeoff.png
        confidence_weak_class_recall.png
        confidence_class_recall_heatmap.png
```

The visualization script reads the saved CSV and JSON
reports, checks that per-class and overall totals reconcile,
recalculates diagnostic percentages and saves five charts.
It does not execute model inference or training.

---

## Current Project Model Status - Day 15

- Development environment configured.
- Image preprocessing and enhancement implemented.
- Image validation and pipeline implemented.
- CarDD dataset collected, validated and converted.
- Ground truth annotation visualization completed.
- CPU-based YOLO environment verified.
- Pretrained object inference verified.
- Custom training pipeline verified.
- CPU pilot training completed.
- Class-aware training experiment completed.
- Controlled checkpoint comparison completed.
- Bounding box size and statistical analysis completed.
- Input resolution evaluation completed.
- Fixed-threshold detection error analysis completed.
- Class-wise detection error analysis completed.
- Eighteen annotated diagnostic examples generated.
- Five statistical error visualization charts generated.
- Controlled eight-threshold confidence sweep completed.
- Day 14 baseline consistency check matched.
- Per-class recall and weak-class recall analyzed.
- Five confidence threshold charts generated.
- Best tested pooled-F1 operating point identified (0.50).
- Best experimental checkpoint and evaluated
  resolution identified.
- Full-dataset training pending.
- Independent reserved-test evaluation pending.

## Known Model Limitations

- The experimental model is not yet reliable
  for real-world vehicle damage inspection.
- Recall remains low and several classes have
  very low AP50-95.
- Cracks, scratches and dents require improvement.
- At the best tested confidence threshold, pooled recall
  is 10.38%, pooled F1 is 16.62%, and weak-class recall is
  only 0.14%. These are not mAP metrics.
- Thresholds above 0.50 remain untested.
- Experimental training used limited subsets
  and very few epochs.
- Higher-resolution training has not yet
  been evaluated.
- CPU hardware limits experiment scale.
- GPU training configurations are not yet verified.
- Bounding box detection does not provide
  exact physical damage area or damage severity.
- Automated service recommendation and final
  application model integration remain pending.

## Next Development Stage

- Use confidence sensitivity findings to guide controlled
  small-damage training experiments.
- Investigate additional operating points where useful.
- Investigate small and thin damage detection.
- Evaluate suitable augmentation strategies.
- Prepare controlled higher-resolution training.
- Increase training dataset coverage and duration.
- Compare new checkpoints using common
  validation settings.
- Preserve the test split for independent
  final evaluation.
- Improve overall and per-class detection performance.
- Prepare full-dataset model training.

## Model Documentation and Reproducibility

The project retains configuration files,
training scripts and evaluation scripts to
support repeatable experiments.

Local model weights, generated training artifacts
and dataset files are excluded from Git tracking.

The original CarDD dataset remains unchanged.

For dataset preparation, distribution and
bounding box analysis, see docs/dataset.md.

---

**AutoInspect AI - Model Documentation**

**Development Stage: Day 15 / 90**
