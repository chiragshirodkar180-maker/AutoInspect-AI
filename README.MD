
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

Under Development - Day 8 of 90 Completed

## Technology Stack

### Programming Language
- Python 3.11

### Image Processing and Artificial Intelligence
- OpenCV
- Pillow
- YOLO (planned model training)
- PyTorch (planned)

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
            datasets/
                raw/
                yolo/
        docs/
        notebooks/
        reports/
        scripts/
        tests/
        main.py
        requirements.txt
        .gitignore
        LICENSE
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
- Colour-coded damage annotation visualization.
- Batch dataset visualization.
- Automated annotation summary report.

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
- Prepared the dataset for future model training.

### Day 8 - Bounding Box Visualization

- Implemented normalized coordinate denormalization.
- Converted YOLO bounding boxes into pixel coordinates.
- Visualized vehicle damage annotations using OpenCV.
- Assigned unique colours to six damage categories.
- Developed batch annotation visualization.
- Generated 13 unique annotated sample images.
- Created a combined annotation summary using Pillow.
- Performed an initial visual review of annotations.

## Day 8 - Visualization Results

| Dataset Split | Sample Images |
|---------------|---------------|
| Training | 5 |
| Validation | 3 |
| Testing | 5 |
| Total | 13 |

The generated visualizations represent existing
dataset annotations, not AI model predictions.

## Dataset Utility Scripts

| Script | Purpose |
|--------|---------|
| analyze_dataset.py | Analyze dataset statistics |
| validate_dataset.py | Validate COCO images and annotations |
| convert_coco_to_yolo.py | Convert COCO annotations to YOLO |
| verify_yolo_dataset.py | Verify generated YOLO labels |
| create_dataset_config.py | Generate data.yaml |
| visualize_annotations.py | Draw damage bounding boxes |
| visualize_dataset_samples.py | Generate annotated samples |
| create_annotation_summary.py | Generate combined annotation report |

## Installation

Clone the repository:

    git clone https://github.com/chiragshirodkar180-maker/AutoInspect-AI.git
    cd AutoInspect-AI

Create a virtual environment using Python 3.11:

    py -3.11 -m venv .venv

Activate the virtual environment on Windows:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

Run the project entry point:

    python main.py

## Dataset Preparation

Download the CarDD dataset from its original source,
subject to its licensing requirements.

Extract the dataset into:

    data/datasets/raw/CarDD_release/

Run the following preparation scripts:

    python scripts/analyze_dataset.py
    python scripts/validate_dataset.py
    python scripts/convert_coco_to_yolo.py
    python scripts/verify_yolo_dataset.py
    python scripts/create_dataset_config.py

The converted dataset and its configuration will be
stored in data/datasets/yolo/.

## Annotation Visualization

Run the individual annotation visualization:

    python scripts/visualize_annotations.py

Generate multiple annotated dataset samples:

    python scripts/visualize_dataset_samples.py

Create the combined annotation summary:

    python scripts/create_annotation_summary.py

Generated visualization directory:

    data/processed/visualizations/

Generated summary report:

    annotation_summary.png

## Upcoming Features

- YOLO training environment setup.
- YOLO model selection and training.
- Automated vehicle damage detection.
- Vehicle damage classification.
- Damage severity estimation.
- Model performance evaluation.
- Backend API development.
- Interactive inspection dashboard.
- Database integration.
- Automated service recommendations.
- PDF inspection report generation.

## Current Limitations

- AI model training has not started.
- Visualized annotations are original dataset labels.
- Damage severity prediction is not implemented.
- Image preprocessing is currently experimental.
- Dataset classes have unequal distributions.
- Full annotation quality inspection remains pending.

## Dataset Privacy

Dataset images, generated labels, local visualizations,
local outputs and virtual environment files are excluded
from Git tracking.

Third-party dataset usage must comply with the original
dataset licensing requirements.

## License

The original project source code is released under
the MIT License.

Third-party datasets and libraries remain subject to
their respective licenses.
