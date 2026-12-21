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

Under Development - Day 10 of 90

Initial custom model training completed successfully.
Full dataset training and model optimization are pending.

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

### Backend and User Interface

- FastAPI
- Uvicorn
- Streamlit

### Database and Reporting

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
            datasets/
                raw/
                yolo/
                yolo_smoke/
                    images/
                        train/
                        val/
                    labels/
                        train/
                        val/
                    data.yaml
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
        tests/
        main.py
        requirements.txt
        requirements-ml-cpu.txt
        .gitignore
        LICENSE
        LICENSE-MIT-legacy
        README.MD

## Implemented Features

- Python development environment.
- Modular project architecture.
- Image loading and resizing.
- Grayscale image conversion.
- Gaussian noise reduction.
- Canny edge detection.
- CLAHE contrast enhancement.
- Brightness and contrast adjustment.
- Image validation and exception handling.
- Automated image preprocessing pipeline.
- CarDD dataset analysis.
- COCO annotation validation.
- COCO to YOLO dataset conversion.
- YOLO label verification.
- YOLO dataset configuration generation.
- Bounding box coordinate conversion.
- Colour-coded annotation visualization.
- Batch dataset visualization.
- Automated annotation summary report.
- PyTorch CPU environment.
- Pretrained YOLO11n model loading.
- Initial AI object detection.
- Prediction image generation.
- Reproducible smoke test dataset preparation.
- Transfer learning implementation.
- Initial custom YOLO model training.
- Model checkpoint generation.
- Training and validation metric generation.
- Custom damage class verification.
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

| YOLO Class ID | Damage Category | Annotations |
|---------------|-----------------|-------------|
| 0 | Dent | 2543 |
| 1 | Scratch | 3595 |
| 2 | Crack | 898 |
| 3 | Glass shatter | 681 |
| 4 | Lamp broken | 704 |
| 5 | Tire flat | 319 |

## Development Progress

### Day 1 - Project Initialization

- Installed and configured Python 3.11.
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
- Created an automated image preprocessing pipeline.
- Tested valid and invalid image inputs.

### Day 6 - Dataset Collection and Analysis

- Collected the CarDD dataset.
- Extracted COCO annotation files.
- Analyzed 4000 images and 8740 annotations.
- Identified six damage categories.
- Analyzed training, validation and testing splits.
- Created reusable dataset analysis documentation.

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
- Created a combined annotation summary using Pillow.
- Performed an initial visual review of annotations.

### Day 9 - YOLO Model and Environment Setup

- Verified hardware compatibility.
- Installed PyTorch and Torchvision CPU versions.
- Resolved the Windows DLL dependency issue.
- Verified PyTorch tensor generation.
- Installed Ultralytics YOLO.
- Verified Python package dependencies.
- Selected the YOLO11n detection model.
- Downloaded and loaded pretrained model weights.
- Performed the first AI object detection experiment.
- Generated an annotated prediction image.
- Created model documentation.
- Added CPU-specific dependency requirements.
- Adopted GNU AGPL-3.0 for the integrated project.

### Day 10 - First Custom YOLO Training

- Implemented a smoke test dataset preparation script.
- Selected 64 training and 16 validation images.
- Preserved the original dataset splits.
- Ensured all six damage categories were represented.
- Generated a separate YOLO dataset configuration.
- Installed and configured PyYAML.
- Implemented YOLO11n transfer learning.
- Configured lightweight CPU training.
- Successfully completed one training epoch.
- Generated best.pt and last.pt checkpoints.
- Verified all six custom damage classes.
- Generated validation prediction images.
- Generated training and validation metrics.
- Identified initial classification limitations.
- Updated dataset and model documentation.

## Day 8 - Visualization Results

| Dataset Split | Sample Images |
|---------------|---------------|
| Training | 5 |
| Validation | 3 |
| Testing | 5 |
| Total | 13 |

## Day 9 - AI Model Information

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

## Day 9 - First AI Inference Results

| Metric | Result |
|--------|--------|
| Detected object | Car |
| Detected objects | 1 |
| Confidence score | 72.24% |
| Preprocessing time | 7.6 ms |
| Inference time | 132.3 ms |
| Postprocessing time | 8.5 ms |
| Total reported processing time | 148.4 ms |

The confidence score represents a single pretrained
model detection, not overall project accuracy.

The original pretrained model recognizes general
COCO objects rather than the six custom vehicle
damage categories.

## Day 10 - Smoke Test Dataset

A lightweight subset of CarDD was created to test
the custom model training pipeline on limited hardware.

| Dataset Split | Images |
|---------------|--------|
| Training | 64 |
| Validation | 16 |
| Total | 80 |

### Sampling Strategy

- Random seed: 42.
- All six damage categories represented.
- Original training and validation splits preserved.
- Testing dataset excluded from training.
- Original dataset remains unchanged.

The smoke dataset is intended for pipeline
verification rather than final model evaluation.

## Day 10 - Training Configuration

| Parameter | Value |
|-----------|-------|
| Base model | YOLO11n |
| Training method | Transfer learning |
| Training images | 64 |
| Validation images | 16 |
| Epochs | 1 |
| Batch size | 2 |
| Image size | 320 x 320 |
| Device | CPU |
| CPU threads | 2 |
| Workers | 0 |
| Random seed | 42 |
| Image caching | Disabled |
| Automatic mixed precision | Disabled |
| Mosaic augmentation | Disabled |
| Damage categories | 6 |

## Day 10 - Training Results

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

The reported metrics are from the final checkpoint
validation. The per-epoch results recorded in
results.csv differ slightly.

### Generated Training Outputs

- best.pt
- last.pt
- args.yaml
- results.csv
- Training batch visualizations.
- Validation ground truth images.
- Validation prediction images.
- Confusion matrices.
- Precision and recall curves.
- Training metric visualizations.

### Model Verification

The custom model checkpoint was loaded successfully.

All six custom damage categories were verified:

- Dent
- Scratch
- Crack
- Glass shatter
- Lamp broken
- Tire flat

### Initial Performance Analysis

The smoke test confirmed that the custom model
training and prediction pipeline functions correctly.

However, incorrect damage classifications, overlapping
bounding boxes, and false-positive predictions were
observed during validation.

The initial model is not suitable for reliable vehicle
damage assessment.

Additional training using the full dataset and improved
training configurations is required.

## Dataset and Model Utility Scripts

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
| test_yolo_model.py | Test pretrained YOLO model loading |
| test_yolo_inference.py | Execute pretrained object detection |
| prepare_smoke_dataset.py | Generate a small training dataset |
| train_smoke_model.py | Train and validate the initial custom model |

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

Install remaining project dependencies:

    python -m pip install -r requirements.txt

Verify dependencies:

    python -m pip check

For NVIDIA GPU systems, install a compatible
CUDA-enabled PyTorch build instead of the CPU build
using the official PyTorch installation instructions.

Run the initial project entry point:

    python main.py

## Dataset Preparation

Download the CarDD dataset from its original source,
subject to its licensing requirements.

Extract the dataset into:

    data/datasets/raw/CarDD_release/

Run:

    python scripts/analyze_dataset.py
    python scripts/validate_dataset.py
    python scripts/convert_coco_to_yolo.py
    python scripts/verify_yolo_dataset.py
    python scripts/create_dataset_config.py

## Annotation Visualization

Run:

    python scripts/visualize_annotations.py
    python scripts/visualize_dataset_samples.py
    python scripts/create_annotation_summary.py

Output directory:

    data/processed/visualizations/

## Pretrained Model Testing

Load and test the YOLO model:

    python scripts/test_yolo_model.py

Place a suitable image named sample_car.jpg inside
data/uploads/ before running inference.

Run the pretrained inference experiment:

    python scripts/test_yolo_inference.py

Prediction output directory:

    data/processed/predictions/

## Custom Model Smoke Testing

Complete the dataset preparation and pretrained
model loading steps before custom model training.

Generate the smoke test dataset:

    python scripts/prepare_smoke_dataset.py

Verify the generated configuration:

    Get-Content data/datasets/yolo_smoke/data.yaml

Start custom model training:

    python scripts/train_smoke_model.py

Default output directory for the first training run:

    data/processed/training/day10_smoke/

Model checkpoints:

    weights/best.pt
    weights/last.pt

Training results:

    results.csv

Subsequent training runs may use incremented
output directory names to preserve previous results.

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
| Smoke test dataset preparation | Completed |
| Initial custom model training | Completed |
| Full dataset training | Pending |
| Model performance optimization | Pending |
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

- Full CarDD dataset training.
- GPU-based training configuration.
- Model performance optimization.
- Precision, recall and mAP evaluation.
- Damage severity estimation.
- Damage classification improvements.
- Backend API development.
- Interactive inspection dashboard.
- Database integration.
- Automated service recommendations.
- PDF inspection report generation.
- Application deployment.

## Current Limitations

- Initial custom model training used only 64 images.
- Training was limited to one epoch.
- Initial damage detection metrics are low.
- Incorrect damage classifications were observed.
- Reliable damage detection is not achieved yet.
- Dataset classes have unequal distributions.
- Full annotation quality inspection remains pending.
- Damage severity prediction is not implemented.
- CPU-based full dataset training may be slow.
- Full dataset training and testing remain pending.
- The application interface is not yet implemented.

## Documentation

Detailed project documentation is available in:

- [Dataset Documentation](docs/dataset.md)
- [Model Documentation](docs/model.md)

## Dataset Privacy

Dataset images, generated labels, model weights,
local outputs and virtual environments are excluded
from Git tracking.

Dataset usage and redistribution must comply with
the original CarDD licensing requirements.

Users must obtain the original dataset separately
and follow the dataset preparation instructions.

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