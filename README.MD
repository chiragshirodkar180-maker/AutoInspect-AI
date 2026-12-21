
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

Under Development - Day 9 of 90 Completed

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
            datasets/
                raw/
                yolo/
        docs/
            dataset.md
            model.md
        notebooks/
        reports/
        scripts/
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

## First AI Inference Results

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

Custom damage detection training is pending.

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

## Upcoming Features

- Custom YOLO training configuration.
- Vehicle damage detection model training.
- Model performance evaluation.
- Damage severity estimation.
- Backend API development.
- Interactive inspection dashboard.
- Database integration.
- Automated service recommendations.
- PDF inspection report generation.

## Current Limitations

- Custom damage detection training has not started.
- The pretrained model recognizes general COCO objects.
- Damage severity prediction is not implemented.
- Dataset classes have unequal distributions.
- Full annotation quality inspection remains pending.
- CPU-based training may be computationally slow.

## Dataset Privacy

Dataset images, generated labels, model weights,
local outputs and virtual environments are excluded
from Git tracking.

Dataset usage and redistribution must comply with
the original CarDD licensing requirements.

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
