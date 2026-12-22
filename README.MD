# AutoInspect AI

### Intelligent Vehicle Damage Detection, Classification and Automated Service Recommendation System

AutoInspect AI is an artificial intelligence and computer
vision project designed to detect vehicle damage from
images, classify damage types, estimate damage severity,
and generate automated service recommendations.

## Project Objectives

- Automate vehicle damage inspection.
- Detect and classify vehicle damage.
- Estimate damage severity.
- Generate service and repair recommendations.
- Generate digital vehicle inspection reports.
- Reduce manual inspection effort.

## Project Status

Under Development - Day 11 of 90

Initial custom model training and controlled model
evaluation have been completed.

Full dataset training, model optimization and
application development are pending.

## Technology Stack

### Programming Language

- Python 3.11

### Image Processing and Artificial Intelligence

- OpenCV
- Pillow
- PyTorch
- Torchvision
- Ultralytics YOLO
- YOLO11n
- PyYAML

### Planned Backend and User Interface

- FastAPI
- Uvicorn
- Streamlit

### Planned Database and Reporting

- SQLite
- SQLAlchemy
- ReportLab

### Development Tools

- Visual Studio Code
- Git
- GitHub

## Project Architecture

    AutoInspectAI/
        app/
            api/
            core/
            models/
            services/
            utils/
        configs/
            training.yaml
        data/
            uploads/
            processed/
                visualizations/
                predictions/
                training/
                    day10_smoke/
                        weights/
                            best.pt
                            last.pt
                        results.csv
                        args.yaml
                    cpu_pilot/
                        weights/
                            best.pt
                            last.pt
                        results.csv
                        args.yaml
                evaluation/
                    model_comparison.csv
            datasets/
                raw/
                yolo/
                yolo_smoke/
        docs/
            dataset.md
            model.md
        notebooks/
        reports/
        scripts/
            analyze_dataset.py
            validate_dataset.py
            convert_coco_to_yolo.py
            verify_yolo_dataset.py
            create_dataset_config.py
            visualize_annotations.py
            visualize_dataset_samples.py
            create_annotation_summary.py
            test_yolo_model.py
            test_yolo_inference.py
            prepare_smoke_dataset.py
            train_smoke_model.py
            train_model.py
            compare_models.py
        tests/
        main.py
        requirements.txt
        requirements-ml-cpu.txt
        .gitignore
        LICENSE
        LICENSE-MIT-legacy
        README.MD

## Implemented Features

### Image Processing

- Image loading and resizing.
- Grayscale image conversion.
- Gaussian noise reduction.
- Canny edge detection.
- CLAHE contrast enhancement.
- Brightness and contrast adjustment.
- Image validation and exception handling.
- Automated image preprocessing pipeline.

### Dataset Engineering

- CarDD dataset analysis.
- COCO annotation validation.
- COCO to YOLO dataset conversion.
- YOLO label verification.
- Dataset configuration generation.
- Bounding box coordinate conversion.
- Colour-coded annotation visualization.
- Batch dataset visualization.
- Automated annotation summary generation.
- Reproducible smoke test dataset preparation.

### Artificial Intelligence

- PyTorch CPU environment.
- Pretrained YOLO11n model integration.
- Initial AI object detection.
- Transfer learning implementation.
- Custom YOLO model training.
- Model checkpoint generation.
- CPU and GPU training profiles.
- YAML-based training configuration.
- Command-line training interface.
- Dry-run configuration validation.
- CPU pilot training.
- Controlled model performance comparison.
- Precision, recall and mAP evaluation.
- Confusion matrix analysis.
- Validation prediction visualization.

## Dataset Information

Dataset: Car Damage Detection Dataset (CarDD)

Source: https://cardd-ustc.github.io/

| Dataset Split | Images | Annotations |
|---------------|--------|-------------|
| Training | 2816 | 6211 |
| Validation | 810 | 1744 |
| Testing | 374 | 785 |
| Total | 4000 | 8740 |

## Damage Categories

| YOLO ID | Category | Annotations |
|---------|----------|-------------|
| 0 | Dent | 2543 |
| 1 | Scratch | 3595 |
| 2 | Crack | 898 |
| 3 | Glass shatter | 681 |
| 4 | Lamp broken | 704 |
| 5 | Tire flat | 319 |

## Development Progress

### Day 1 - Project Initialization

- Configured Python 3.11 and Visual Studio Code.
- Created a Python virtual environment.
- Initialized the Git repository.
- Published the project on GitHub.

### Day 2 - Project Architecture

- Created a modular folder structure.
- Installed required Python libraries.
- Created requirements.txt.
- Verified library imports.

### Day 3 - Image Preprocessing

- Implemented image loading.
- Extracted image dimensions and channels.
- Implemented image resizing.
- Implemented grayscale conversion.
- Saved processed images.

### Day 4 - Advanced Image Processing

- Implemented Gaussian blur.
- Implemented Canny edge detection.
- Implemented CLAHE contrast enhancement.
- Implemented brightness and contrast adjustment.
- Created a reusable image enhancement module.

### Day 5 - Automated Image Pipeline

- Implemented image format validation.
- Added file size and dimension validation.
- Added exception handling.
- Created an automated preprocessing pipeline.
- Tested valid and invalid image inputs.

### Day 6 - Dataset Collection and Analysis

- Collected the CarDD dataset.
- Extracted COCO annotation files.
- Analyzed 4000 images and 8740 annotations.
- Identified six damage categories.
- Analyzed the dataset distribution.
- Created reusable dataset documentation.

### Day 7 - YOLO Dataset Preparation

- Validated original COCO images and annotations.
- Completed validation with zero detected errors.
- Converted COCO annotations into YOLO format.
- Generated 4000 YOLO label files.
- Converted 8740 bounding box annotations.
- Verified YOLO labels with zero detected errors.
- Generated data.yaml configuration.

### Day 8 - Bounding Box Visualization

- Converted normalized YOLO coordinates into pixels.
- Visualized damage annotations using OpenCV.
- Assigned colours to six damage categories.
- Developed batch annotation visualization.
- Generated 13 unique annotated sample images.
- Created a combined annotation summary.
- Performed an initial visual review of annotations.

### Day 9 - YOLO Model Integration

- Verified hardware compatibility.
- Installed PyTorch and Torchvision CPU versions.
- Resolved Windows DLL dependency issues.
- Verified PyTorch tensor generation.
- Installed Ultralytics YOLO.
- Verified Python package dependencies.
- Loaded pretrained YOLO11n weights.
- Performed first AI object detection.
- Generated an annotated prediction image.
- Created model documentation.
- Added CPU-specific dependency requirements.
- Adopted GNU AGPL-3.0 licensing.

### Day 10 - First Custom Model Training

- Created a smoke test dataset.
- Selected 64 training images.
- Selected 16 validation images.
- Preserved the original dataset splits.
- Installed and configured PyYAML.
- Implemented YOLO11n transfer learning.
- Completed one CPU training epoch.
- Generated best.pt and last.pt checkpoints.
- Verified all six custom damage categories.
- Generated validation prediction images.
- Identified initial model limitations.

### Day 11 - Configurable Training and Evaluation

- Created configs/training.yaml.
- Implemented CPU and GPU training profiles.
- Developed a reusable training script.
- Implemented command-line argument parsing.
- Verified both training configurations.
- Completed three CPU pilot training epochs.
- Used 10% of the original training split.
- Evaluated the full validation split.
- Generated training and validation metrics.
- Analyzed the normalized confusion matrix.
- Implemented controlled model comparison.
- Demonstrated measurable model improvement.
- Updated dataset and model documentation.

## Day 8 - Visualization Results

| Dataset Split | Sample Images |
|---------------|---------------|
| Training | 5 |
| Validation | 3 |
| Testing | 5 |
| Total | 13 |

## Day 9 - Pretrained Model Information

| Parameter | Value |
|-----------|-------|
| Model | YOLO11n |
| Task | Object detection |
| Layers | 181 |
| Parameters | 2624080 |
| Computational complexity | 6.7 GFLOPs |
| Pretrained classes | 80 |
| PyTorch | 2.16.0+cpu |
| Ultralytics | 8.4.251 |
| Processing device | CPU |

### First AI Inference Results

| Metric | Result |
|--------|--------|
| Detected object | Car |
| Detected objects | 1 |
| Confidence score | 72.24% |
| Preprocessing time | 7.6 ms |
| Inference time | 132.3 ms |
| Postprocessing time | 8.5 ms |
| Total processing time | 148.4 ms |

The first pretrained inference experiment detected
a vehicle using general COCO object categories.

The confidence score does not represent overall
vehicle damage detection accuracy.

## Day 10 - Smoke Test Dataset

| Split | Images |
|-------|--------|
| Training | 64 |
| Validation | 16 |
| Total | 80 |

### Sampling Strategy

- Random seed: 42.
- All six damage categories represented.
- Original dataset splits preserved.
- Test dataset excluded from training.
- Original dataset unchanged.

### Smoke Test Configuration

| Parameter | Value |
|-----------|-------|
| Model | YOLO11n |
| Epochs | 1 |
| Batch size | 2 |
| Image size | 320 x 320 |
| Device | CPU |
| Workers | 0 |
| Random seed | 42 |
| Image caching | Disabled |
| Mixed precision | Disabled |
| Mosaic augmentation | Disabled |

### Smoke Test Results

| Metric | Result |
|--------|--------|
| Training pipeline time | 34.53 seconds |
| Validation images | 16 |
| Validation annotations | 32 |
| Precision | 3.52% |
| Recall | 49.7% |
| mAP50 | 1.38% |
| mAP50-95 | 0.718% |
| Validation inference time | 48.1 ms/image |

These metrics represent the final checkpoint
validation on the small smoke test dataset.

The smoke test successfully verified the training
pipeline but did not achieve reliable damage detection.

## Day 11 - Training Profiles

Training settings are managed using:

    configs/training.yaml

| Parameter | CPU Pilot | GPU Full |
|-----------|-----------|----------|
| Model | YOLO11n | YOLO11n |
| Training fraction | 10% | 100% |
| Validation images | 810 | 810 |
| Epochs | 3 | 50 |
| Image size | 320 | 640 |
| Batch size | 2 | 2 |
| Device | CPU | GPU 0 |
| Mixed precision | Disabled | Enabled |
| Workers | 0 | 0 |
| Random seed | 42 | 42 |
| Patience | 5 | 10 |

The CPU pilot profile has been successfully tested.

The GPU profile is prepared for future training
on compatible CUDA-enabled hardware.

Actual GPU settings may require adjustment based
on available GPU memory.

## Day 11 - CPU Pilot Training Results

| Metric | Result |
|--------|--------|
| Training pipeline time | 560.34 seconds |
| Training epochs | 3 |
| Training fraction | 10% |
| Validation images | 810 |
| Validation inference time | 36.4 ms/image |

### Epoch-wise Performance

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| 1 | 36.47% | 12.97% | 14.54% | 10.23% |
| 2 | 63.87% | 20.99% | 26.10% | 20.69% |
| 3 | 65.19% | 23.53% | 28.23% | 22.90% |

### Training Loss Analysis

| Metric | Epoch 1 | Epoch 3 |
|--------|---------|---------|
| Box loss | 1.69486 | 1.48148 |
| Classification loss | 3.64207 | 2.52990 |
| DFL loss | 1.61222 | 1.47105 |

The reduction in training losses and improvement
in validation metrics indicate that the model is
learning vehicle damage features.

## Controlled Model Performance Comparison

The Day 10 and Day 11 model checkpoints were
evaluated using identical validation settings
on the full 810-image validation split.

| Metric | Day 10 | Day 11 | Improvement |
|--------|--------|--------|-------------|
| Precision | 0.67% | 65.13% | +64.46 pp |
| Recall | 13.28% | 23.40% | +10.12 pp |
| mAP50 | 0.87% | 28.16% | +27.29 pp |
| mAP50-95 | 0.35% | 22.86% | +22.51 pp |

pp = percentage points.

These results are from a separate controlled
validation experiment and may differ slightly
from the original training metrics.

The Day 11 model demonstrates improved performance
over the initial smoke test model.

However, the model is still experimental and is
not suitable for reliable real-world inspections.

The independent test dataset remains reserved
for final model evaluation.

## Confusion Matrix Analysis

| Damage Category | Correctly Matched Proportion |
|-----------------|------------------------------|
| Dent | 41% |
| Scratch | 32% |
| Crack | 1% |
| Glass shatter | 98% |
| Lamp broken | 39% |
| Tire flat | 85% |

These values represent diagonal entries from
the normalized confusion matrix and are not
overall model accuracy or per-class precision.

### Observations

- Glass shatter and tire flat show stronger recognition.
- Dent and scratch require further improvement.
- Crack detection requires significant improvement.
- Incorrect predictions and missed detections remain.
- Additional training and class imbalance analysis
  are required.

## Model Evaluation Metrics

| Metric | Purpose |
|--------|---------|
| Precision | Measures correctness of positive predictions |
| Recall | Measures successful detection of actual instances |
| mAP50 | Mean average precision at IoU 0.50 |
| mAP50-95 | Mean average precision across IoU 0.50 to 0.95 |
| Box loss | Measures bounding box prediction error |
| Classification loss | Measures classification error |
| DFL loss | Helps optimize bounding box localization |

## Utility Scripts

| Script | Purpose |
|--------|---------|
| analyze_dataset.py | Analyze dataset statistics |
| validate_dataset.py | Validate COCO images and annotations |
| convert_coco_to_yolo.py | Convert COCO annotations to YOLO |
| verify_yolo_dataset.py | Verify generated YOLO labels |
| create_dataset_config.py | Generate data.yaml |
| visualize_annotations.py | Draw damage bounding boxes |
| visualize_dataset_samples.py | Generate annotated samples |
| create_annotation_summary.py | Generate annotation report |
| test_yolo_model.py | Verify pretrained model loading |
| test_yolo_inference.py | Perform pretrained inference |
| prepare_smoke_dataset.py | Generate smoke test dataset |
| train_smoke_model.py | Execute smoke test training |
| train_model.py | Execute configurable model training |
| compare_models.py | Compare trained model performance |

## Installation

Clone the repository:

    git clone https://github.com/chiragshirodkar180-maker/AutoInspect-AI.git
    cd AutoInspect-AI

Create a virtual environment:

    py -3.11 -m venv .venv

Activate the virtual environment on Windows:

    .\.venv\Scripts\Activate.ps1

Install CPU-specific PyTorch dependencies:

    python -m pip install -r requirements-ml-cpu.txt

Install remaining dependencies:

    python -m pip install -r requirements.txt

Verify dependencies:

    python -m pip check

For GPU training, install a compatible CUDA-enabled
PyTorch build using the official PyTorch installation
instructions instead of the CPU-specific build.

Run the project entry point:

    python main.py

## Dataset Preparation

Download CarDD from its original source, subject
to the dataset licensing requirements.

Extract the dataset into:

    data/datasets/raw/CarDD_release/

Run:

    python scripts/analyze_dataset.py
    python scripts/validate_dataset.py
    python scripts/convert_coco_to_yolo.py
    python scripts/verify_yolo_dataset.py
    python scripts/create_dataset_config.py

## Annotation Visualization

    python scripts/visualize_annotations.py
    python scripts/visualize_dataset_samples.py
    python scripts/create_annotation_summary.py

Output directory:

    data/processed/visualizations/

## Pretrained Model Testing

    python scripts/test_yolo_model.py

Place a suitable image named sample_car.jpg inside
data/uploads/ before running inference.

    python scripts/test_yolo_inference.py

Output directory:

    data/processed/predictions/

## Smoke Test Training

    python scripts/prepare_smoke_dataset.py
    python scripts/train_smoke_model.py

Output directory:

    data/processed/training/day10_smoke/

## Configurable Training

Verify configuration without starting training:

    python scripts/train_model.py --profile cpu_pilot --dry-run
    python scripts/train_model.py --profile gpu_full --dry-run

Start CPU pilot training:

    python scripts/train_model.py --profile cpu_pilot

Default first-run output directory:

    data/processed/training/cpu_pilot/

Start full GPU training only when compatible
CUDA-enabled hardware and PyTorch are available:

    python scripts/train_model.py --profile gpu_full

Default first-run output directory:

    data/processed/training/gpu_full/

Subsequent runs may generate incremented directory
names to preserve previous training artifacts.

## Model Performance Comparison

After completing the Day 10 smoke test and Day 11
CPU pilot training, run:

    python scripts/compare_models.py

The comparison script expects the original
day10_smoke and cpu_pilot checkpoint paths.

Output report:

    data/processed/evaluation/model_comparison.csv

View the report using PowerShell:

    Get-Content data/processed/evaluation/model_comparison.csv

## Generated Model Artifacts

- best.pt
- last.pt
- args.yaml
- results.csv
- Training metric visualizations.
- Confusion matrices.
- Precision-recall curves.
- Training batch visualizations.
- Validation ground truth images.
- Validation prediction images.
- Model comparison report.

## Development Roadmap

| Development Stage | Status |
|-------------------|--------|
| Project initialization | Completed |
| Project architecture | Completed |
| Image preprocessing | Completed |
| Image enhancement | Completed |
| Image validation | Completed |
| Automated image pipeline | Completed |
| Dataset collection | Completed |
| Dataset analysis | Completed |
| Dataset validation | Completed |
| COCO to YOLO conversion | Completed |
| Annotation visualization | Completed |
| YOLO environment setup | Completed |
| Pretrained inference | Completed |
| Smoke test dataset | Completed |
| Initial custom training | Completed |
| Configurable training | Completed |
| CPU pilot training | Completed |
| Controlled model comparison | Completed |
| GPU training configuration | Prepared |
| Full dataset training | Pending |
| Class imbalance optimization | Pending |
| Final model evaluation | Pending |
| Damage severity estimation | Pending |
| Backend API development | Pending |
| Interactive dashboard | Pending |
| Database integration | Pending |
| Service recommendations | Pending |
| PDF inspection reports | Pending |
| Final application testing | Pending |
| Deployment | Pending |

## Upcoming Features

- Full dataset model training.
- GPU-based training.
- Class imbalance analysis and optimization.
- Improved vehicle damage recognition.
- Model performance optimization.
- Damage severity estimation.
- Backend API development.
- Interactive inspection dashboard.
- Database integration.
- Automated service recommendations.
- PDF inspection report generation.
- Application deployment.

## Current Limitations

- CPU pilot training used only 10% of training data.
- Pilot training was limited to three epochs.
- Recall remains low.
- Crack detection requires significant improvement.
- Incorrect classifications and missed detections remain.
- Dataset damage categories are imbalanced.
- GPU training remains untested.
- Full dataset training remains pending.
- Independent test evaluation remains pending.
- Damage severity estimation is not implemented.
- The application interface is not yet implemented.
- The model is not ready for real-world inspection use.

## Documentation

Detailed documentation:

- [Dataset Documentation](docs/dataset.md)
- [Model Documentation](docs/model.md)

## Dataset Privacy

Dataset images, generated labels, model weights,
local outputs and virtual environments are excluded
from Git tracking.

Dataset usage and redistribution must comply with
the original CarDD licensing requirements.

Users must obtain the dataset separately and
follow the dataset preparation instructions.

## License

The integrated AutoInspect AI project is licensed
under the GNU Affero General Public License v3.0
(AGPL-3.0-only).

See LICENSE for the complete license terms.

Earlier MIT-licensed releases retain their original
license permissions. The previous license and
copyright notice are preserved in LICENSE-MIT-legacy.

Ultralytics models, third-party libraries and
datasets remain subject to their applicable licenses.

Ultralytics licensing information:
https://www.ultralytics.com/license