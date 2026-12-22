
# AutoInspect AI - Dataset Documentation

## Dataset Information

- Dataset Name: Car Damage Detection Dataset (CarDD)
- Source: https://cardd-ustc.github.io/
- Original Dataset Format: COCO
- Converted Dataset Format: YOLO
- Project: AutoInspect AI
- Development Stage: Day 7
- Total Images: 4000
- Total Annotations: 8740
- Total Damage Categories: 6
- Missing Images: 0

## Dataset Distribution

| Split | Images | Annotations | YOLO Label Files |
|-------|--------|-------------|------------------|
| Training | 2816 | 6211 | 2816 |
| Validation | 810 | 1744 | 810 |
| Testing | 374 | 785 | 374 |
| Total | 4000 | 8740 | 4000 |

## Damage Categories

| COCO ID | YOLO ID | Category | Annotations |
|---------|---------|----------|-------------|
| 1 | 0 | Dent | 2543 |
| 2 | 1 | Scratch | 3595 |
| 3 | 2 | Crack | 898 |
| 4 | 3 | Glass shatter | 681 |
| 5 | 4 | Lamp broken | 704 |
| 6 | 5 | Tire flat | 319 |

## Original Dataset Structure

    CarDD_release/
        CarDD_COCO/
            annotations/
            train2017/
            val2017/
            test2017/
        CarDD_SOD/

## YOLO Dataset Structure

    yolo/
        images/
            train/
            val/
            test/
        labels/
            train/
            val/
            test/
        data.yaml

## COCO Annotation Files

- instances_train2017.json
- instances_val2017.json
- instances_test2017.json

## Day 6 - Dataset Analysis

The dataset was analyzed using a reusable Python
script named scripts/analyze_dataset.py.

All referenced image files were found successfully.
The original dataset splits were preserved.

## Day 7 - Dataset Validation

The original COCO dataset was validated using
scripts/validate_dataset.py.

Validation checks included:

- Missing images
- Unreadable images
- Image dimension mismatches
- Invalid image IDs
- Invalid category IDs
- Invalid bounding box sizes
- Out-of-bound bounding boxes

Total detected validation errors: 0

## COCO to YOLO Conversion

The dataset was converted using
scripts/convert_coco_to_yolo.py.

- Images converted: 4000
- Annotations converted: 8740
- YOLO label files generated: 4000
- Damage categories: 6

COCO bounding boxes were converted to normalized
YOLO bounding box coordinates.

The original dataset remains unchanged.

## YOLO Dataset Verification

The converted dataset was verified using
scripts/verify_yolo_dataset.py.

Verification included:

- Image and label file matching
- Class ID validation
- Normalized coordinate validation
- Bounding box boundary validation
- Image and annotation count verification

Total detected verification errors: 0

## Dataset Configuration

The data.yaml configuration was generated using
scripts/create_dataset_config.py.

The configuration contains:

- Dataset root path
- Training image path
- Validation image path
- Testing image path
- Number of damage classes
- Class names and IDs

## Day 8 - Bounding Box Visualization

YOLO annotations were converted from normalized
coordinates into pixel coordinates using OpenCV.

### Implemented Features

- Bounding box visualization.
- Damage category label visualization.
- Unique colours for six damage classes.
- Batch annotation visualization.
- Automated annotation summary report.

### Visualization Results

| Dataset | Annotated Samples |
|---------|-------------------|
| Training | 5 |
| Validation | 3 |
| Testing | 5 |
| Total | 13 |

### Visualization Scripts

- scripts/visualize_annotations.py
- scripts/visualize_dataset_samples.py
- scripts/create_annotation_summary.py

### Output Directory

data/processed/visualizations/

### Generated Report

annotation_summary.png

An initial visual review was performed on the
generated samples.

The visualized annotations represent existing
dataset labels, not AI model predictions.

## Dataset Limitations

- Unequal damage category distribution.
- Scratch has the highest annotation count.
- Tire flat has the lowest annotation count.
- No direct damage severity labels.
- Limited to six damage categories.
- Visual annotation accuracy requires further review.
- AI model training and evaluation are pending.

## Dataset Privacy and Licensing

Dataset files are excluded from Git tracking.

Dataset usage and redistribution must comply
with the original CarDD licensing requirements.

## Current Status

- Dataset collection completed.
- Dataset analysis completed.
- Dataset validation completed.
- COCO to YOLO conversion completed.
- YOLO verification completed.
- Dataset configuration completed.
- Bounding box visualization completed.
- Batch annotation visualization completed.
- Annotation summary report generated.
- Initial visual annotation review completed.

## Next Development Stage

- Set up the YOLO training environment.
- Understand YOLO model architecture.
- Select a suitable YOLO model.
- Prepare model training configuration.
- Perform initial model training.

## Day 10 - Smoke Test Dataset

A lightweight dataset was created using
scripts/prepare_smoke_dataset.py.

| Split | Images |
|-------|--------|
| Training | 64 |
| Validation | 16 |
| Total | 80 |

### Sampling Strategy

- Reproducible sampling using random seed 42.
- All six damage categories represented.
- Original training and validation splits preserved.
- Testing dataset excluded from training.
- Original CarDD dataset unchanged.

### Purpose

The smoke dataset is used to verify the model
training pipeline with limited computing resources.

It is not intended for final model evaluation.

## Day 11 - CPU Pilot Training Dataset

The CPU pilot experiment used 10% of the original
training split and the full validation split.

| Parameter | Value |
|-----------|-------|
| Available training images | 2816 |
| Training fraction | 10% |
| Validation images | 810 |
| Test images reserved | 374 |

The original CarDD dataset and dataset splits
remain unchanged.

Both Day 10 and Day 11 models were evaluated
using the same validation split for a controlled
performance comparison.

The test split was not used for these evaluations.

## Day 12 - Class Imbalance Analysis

The training and validation class distributions
were analyzed using analyze_class_balance.py.

### Training Class Distribution

| Category | Annotations | Images | Share |
|----------|-------------|--------|-------|
| Dent | 1806 | 1242 | 29.08% |
| Scratch | 2560 | 1507 | 41.22% |
| Crack | 651 | 434 | 10.48% |
| Glass shatter | 475 | 469 | 7.65% |
| Lamp broken | 494 | 489 | 7.95% |
| Tire flat | 225 | 219 | 3.62% |

Training annotation imbalance ratio: 11.38:1

Individual images may contain multiple damage
categories.

### Class-Aware Sampling

A separate training subset was generated using
prepare_balanced_dataset.py.

- Training images: 282
- Validation images: 810
- Random seed: 42
- Duplicate training images: Not selected
- Damage categories: 6
- Original dataset unchanged

The sampling algorithm prioritized categories
with fewer selected images.

Approximately balanced image-level representation
does not guarantee equal annotation counts.

The full validation dataset was preserved.

### Findings

Class-aware sampling improved some damage
categories but reduced overall validation mAP.

Class imbalance is not the only factor
affecting detection performance.