# 🚘 AutoInspect AI

## Intelligent Vehicle Damage Detection System

AutoInspect AI is an AI-powered vehicle inspection system
designed to detect, classify, and assess vehicle exterior
damage and provide automated service recommendations.

## 🎯 Project Objectives

- Automatically detect vehicle damage from images.
- Classify different types of vehicle damage.
- Assess damage severity.
- Generate automated service recommendations.
- Generate detailed PDF inspection reports.
- Develop an interactive web dashboard.

## 🛠️ Planned Technology Stack

- Python 3.11
- YOLO
- OpenCV
- FastAPI
- Streamlit
- SQLite
- ReportLab
- Git and GitHub

## 📅 Development Timeline

90-Day Internship Project

## 📊 Development Progress

- [x] Development environment setup
- [x] Python virtual environment setup
- [x] Initial Python program
- [x] Git initialization
- [ ] Dataset collection
- [ ] Data preprocessing
- [ ] AI model training
- [ ] Damage detection
- [ ] Severity classification
- [ ] Backend development
- [ ] Web dashboard
- [ ] PDF report generation
- [ ] Testing and documentation

## 📌 Project Status

Under active development.

## 🎓 Purpose

Final-year Computer Science Diploma Internship Project.

## Development Log

### Day 1 - Initial Project Setup
- Configured Python 3.11 virtual environment.
- Configured VS Code and Git.
- Successfully executed the initial Python program.
- Created a public GitHub repository.
- Added the MIT License.

### Day 2 - Project Foundation
- Created a modular project folder structure.
- Installed essential Python libraries.
- Successfully verified library imports.
- Generated requirements.txt.
- Initialized Python packages.
- Designed the proposed system architecture.

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/chiragshirodkar180-maker/AutoInspect-AI.git
   cd AutoInspect-AI
   ```

2. Create a virtual environment:

   ```bash
   py -3.11 -m venv .venv
   ```

3. Activate the virtual environment on Windows:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Run the application setup test:

   ```bash
   python main.py
   ```

## Current Status

Project foundation completed. AI model development,
damage detection and dashboard implementation are upcoming.


## Day 3 - Computer Vision and Image Preprocessing

### Completed Tasks

- Verified OpenCV installation.
- Loaded and displayed a damaged vehicle image.
- Extracted image dimensions and color channels.
- Implemented image resizing.
- Implemented grayscale conversion.
- Automated processed image saving.
- Developed a reusable ImageProcessor class.
- Added image validation and error handling.

### Practical Results

| Parameter | Original | Resized | Grayscale |
|-----------|----------|---------|-----------|
| Width | 800 | 640 | 640 |
| Height | 600 | 480 | 480 |
| Channels | 3 | 3 | 1 |

### Run Image Preprocessing

Place a JPEG vehicle image at:
data/uploads/sample_car.jpg

Run the following command:

```bash
python app/services/image_processor.py
```

### Technologies Used

- Python
- OpenCV
- Pathlib
- Object-Oriented Programming

### Current Status

Image preprocessing functionality implemented.
AI damage detection is not yet implemented.

### Next Milestone

Advanced image processing and enhancement.


## Day 4 - Advanced Image Processing and Enhancement

### Completed Tasks

- Implemented Gaussian Blur for noise reduction.
- Implemented Canny Edge Detection.
- Applied CLAHE for local contrast enhancement.
- Implemented brightness and contrast adjustment.
- Automated saving of six processed images.
- Developed a reusable ImageEnhancer class.
- Implemented image validation and error handling.
- Verified both ImageProcessor and ImageEnhancer modules.
- Tested image enhancement without GUI windows.

### Image Processing Parameters

| Technique | Parameters |
|-----------|------------|
| Image resizing | 640 x 480 |
| Gaussian Blur | 5 x 5 kernel |
| Canny Edge Detection | 50, 150 |
| CLAHE | Clip limit 2.0, grid 8 x 8 |
| Brightness and contrast | Alpha 1.2, Beta 20 |

### Generated Outputs

- resized_car.png
- blurred_car.png
- grayscale_car.png
- edges_car.png
- clahe_car.png
- brightness_contrast_car.png

Output directory: data/processed/enhanced/

### Run Image Enhancement

Place a JPEG image at data/uploads/sample_car.jpg.

Run:

    python app/services/image_enhancer.py

### Technologies Used

- Python
- OpenCV
- Pathlib
- Object-Oriented Programming
- Digital Image Processing

### Current Status

Basic and advanced image processing modules
implemented and tested successfully.

### Limitations

- Processing parameters are experimental.
- Fixed output filenames overwrite previous results.
- Fixed resizing may distort other aspect ratios.
- AI-based damage detection is not yet implemented.

### Next Milestone

Image validation and preprocessing pipeline improvements.


## Day 5 - Image Validation and Preprocessing Pipeline

### Completed Tasks

- Implemented a reusable ImageValidator class.
- Added file existence and extension validation.
- Implemented unreadable image detection using OpenCV.
- Added empty file and file size validation.
- Implemented minimum and maximum dimension checks.
- Integrated ImageValidator, ImageProcessor and ImageEnhancer.
- Developed an automated image preprocessing pipeline.
- Generated unique output directories using UUID.
- Successfully generated eight processed images per valid run.

### Image Validation Requirements

| Property | Requirement |
|----------|-------------|
| Formats | JPG, JPEG, PNG, WEBP |
| Maximum file size | 10 MiB |
| Minimum dimensions | 224 x 224 |
| Maximum dimensions | 4096 x 4096 |

### Pipeline Workflow

Input Image
    -> Image Validation
    -> Basic Preprocessing
    -> Advanced Enhancement
    -> Save Processed Images

### New Modules

- app/services/image_validator.py
- app/services/image_pipeline.py

### Run the Pipeline

    python -m app.services.image_pipeline

### Output

- Two basic processed images.
- Six enhanced images.
- Unique output directory for each run.

### Current Limitations

- AI-based vehicle damage detection is not yet implemented.
- Validation checks technical image suitability.
- Image dimensions are checked after decoding.
- Preprocessing parameters require further evaluation.

### Next Milestone

Day 6 - Vehicle Damage Dataset Research and Collection.



---

## Day 6 - Dataset Collection and Analysis

### Objectives

- Research vehicle damage detection datasets.
- Select a suitable dataset for AI model training.
- Download and extract the CarDD dataset.
- Analyze dataset images and COCO annotations.
- Create a reusable dataset analysis script.

### Completed Tasks

- Selected the CarDD dataset.
- Created raw and YOLO dataset directories.
- Verified Git ignore configuration.
- Downloaded and extracted the dataset.
- Inspected COCO annotation files.
- Implemented automated dataset analysis.
- Verified referenced image availability.
- Created detailed dataset documentation.

### Dataset Statistics

| Parameter | Value |
|-----------|-------|
| Total images | 4000 |
| Total annotations | 8740 |
| Damage categories | 6 |
| Training images | 2816 |
| Validation images | 810 |
| Testing images | 374 |
| Missing images | 0 |

### Supported Dataset Categories

1. Dent
2. Scratch
3. Crack
4. Glass shatter
5. Lamp broken
6. Tire flat

### New Files

- scripts/analyze_dataset.py
- docs/dataset.md

### Run Dataset Analysis

```bash
python scripts/analyze_dataset.py
```

### Key Findings

- All referenced image files are available.
- Scratch is the most frequent damage category.
- Tire flat is the least frequent damage category.
- Class imbalance requires further consideration.
- Original dataset splits will be preserved.

### Dataset Source

https://cardd-ustc.github.io/

Dataset files are excluded from the GitHub repository.
Usage must comply with the original licensing terms.

### Current Limitations

- Full image integrity validation is pending.
- Bounding box validation is pending.
- AI model training has not started.

### Next Milestone

COCO annotation validation and YOLO dataset preparation.
