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
