
# AutoInspect AI - Dataset Documentation

## Dataset Information

- Dataset Name: Car Damage Detection Dataset (CarDD)
- Source: https://cardd-ustc.github.io/
- Dataset Format: COCO
- Project: AutoInspect AI
- Development Stage: Day 6
- Total Images: 4000
- Total Annotations: 8740
- Total Damage Categories: 6
- Missing Images: 0

## Dataset Distribution

| Split | Images | Annotations |
|-------|--------|-------------|
| Training | 2816 | 6211 |
| Validation | 810 | 1744 |
| Testing | 374 | 785 |
| Total | 4000 | 8740 |

## Damage Categories

| COCO ID | Category | Annotations |
|---------|----------|-------------|
| 1 | Dent | 2543 |
| 2 | Scratch | 3595 |
| 3 | Crack | 898 |
| 4 | Glass shatter | 681 |
| 5 | Lamp broken | 704 |
| 6 | Tire flat | 319 |

## Dataset Structure

CarDD_release/
    CarDD_COCO/
        annotations/
        train2017/
        val2017/
        test2017/
    CarDD_SOD/

## Annotation Files

- instances_train2017.json
- instances_val2017.json
- instances_test2017.json

## Dataset Analysis

The dataset was analyzed using a reusable Python
script named scripts/analyze_dataset.py.

All referenced image files were found successfully.

The original training, validation and testing
splits will be preserved.

## Dataset Limitations

- Unequal damage category distribution.
- Scratch has the highest annotation count.
- Tire flat has the lowest annotation count.
- No direct damage severity labels.
- Limited to six damage categories.
- Full bounding box and image integrity validation
  is pending.

## Dataset Privacy and Licensing

Dataset files are excluded from Git tracking.

Dataset usage and redistribution must comply
with the original CarDD licensing requirements.

## Next Development Stage

- Validate COCO annotations.
- Convert COCO annotations into YOLO format.
- Generate YOLO dataset configuration.
- Visualize damage bounding boxes.
- Prepare the dataset for model training.
