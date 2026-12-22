# AutoInspect AI

### Intelligent Vehicle Damage Detection, Classification and Automated Service Recommendation System

AutoInspect AI is an artificial intelligence and computer vision project designed to identify vehicle damage from images, classify damage types and generate automated service recommendations.

The project is being developed through a structured 90-day development roadmap.

---

## Project Objectives

- Detect vehicle damage using deep learning.
- Identify and classify multiple damage categories.
- Locate damage using bounding boxes.
- Analyze damage severity.
- Generate vehicle inspection reports.
- Recommend appropriate vehicle repair services.
- Develop a user-friendly inspection interface.
- Reduce manual vehicle inspection effort.

---

## Current Development Status

**Development Stage: Day 12 / 90**

Current phase: Model Training, Dataset Optimization and Performance Evaluation.

The project has successfully completed initial image processing, dataset preparation, annotation visualization, YOLO environment setup, experimental model training and class-aware dataset optimization.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming language |
| OpenCV | Computer vision and image processing |
| NumPy | Numerical operations |
| Pillow | Image handling |
| PyTorch | Deep learning |
| Torchvision | Computer vision utilities |
| Ultralytics YOLO11 | Object detection |
| PyYAML | Configuration management |
| Git | Version control |
| GitHub | Source code management |
| VS Code | Development environment |

### Planned Technologies

- FastAPI
- Uvicorn
- Streamlit
- SQLite
- SQLAlchemy
- ReportLab

---

## Damage Categories

The system is being trained to identify six vehicle damage categories.

| Class ID | Damage Category |
|---|---|
| 0 | Dent |
| 1 | Scratch |
| 2 | Crack |
| 3 | Glass shatter |
| 4 | Lamp broken |
| 5 | Tire flat |

---

## Dataset Information

Dataset: Car Damage Detection Dataset (CarDD)

Source: https://cardd-ustc.github.io/

Original format: COCO

Training format: YOLO

| Dataset Split | Images | Annotations |
|---|---:|---:|
| Training | 2816 | 6211 |
| Validation | 810 | 1744 |
| Testing | 374 | 785 |
| Total | 4000 | 8740 |

### Damage Distribution

| Category | Annotations |
|---|---:|
| Dent | 2543 |
| Scratch | 3595 |
| Crack | 898 |
| Glass shatter | 681 |
| Lamp broken | 704 |
| Tire flat | 319 |

The original dataset splits are preserved.

The testing split is reserved for future model performance evaluation.

---

## Project Structure

```text
AutoInspectAI/
|
|-- app/
|   |-- api/
|   |-- core/
|   |-- models/
|   |-- services/
|   |-- utils/
|
|-- configs/
|   |-- training.yaml
|
|-- data/
|   |-- uploads/
|   |-- processed/
|   |   |-- enhanced/
|   |   |-- pipeline/
|   |   |-- predictions/
|   |   |-- visualizations/
|   |   |-- analysis/
|   |   |   |-- class_balance.csv
|   |   |-- evaluation/
|   |   |   |-- model_comparison.csv
|   |   |   |-- per_class_comparison.csv
|   |   |-- training/
|   |       |-- day10_smoke/
|   |       |-- cpu_pilot/
|   |       |-- balanced_cpu/
|   |
|   |-- datasets/
|       |-- raw/
|       |-- yolo/
|       |-- yolo_smoke/
|       |-- yolo_balanced/
|
|-- docs/
|   |-- dataset.md
|   |-- model.md
|
|-- notebooks/
|-- reports/
|
|-- scripts/
|   |-- analyze_class_balance.py
|   |-- analyze_dataset.py
|   |-- compare_models.py
|   |-- convert_coco_to_yolo.py
|   |-- create_annotation_summary.py
|   |-- create_dataset_config.py
|   |-- prepare_balanced_dataset.py
|   |-- prepare_smoke_dataset.py
|   |-- test_yolo_inference.py
|   |-- test_yolo_model.py
|   |-- train_model.py
|   |-- train_smoke_model.py
|   |-- validate_dataset.py
|   |-- verify_yolo_dataset.py
|   |-- visualize_annotations.py
|   |-- visualize_dataset_samples.py
|
|-- tests/
|-- main.py
|-- requirements.txt
|-- requirements-ml-cpu.txt
|-- .gitignore
|-- LICENSE
|-- LICENSE-MIT-legacy
|-- README.MD
```

Dataset files, generated outputs and model weights are stored locally and excluded from Git tracking.

---

## Development Progress

### Day 1 - Project Initialization

- Created the project directory.
- Configured Python virtual environment.
- Initialized Git repository.
- Configured GitHub repository.
- Installed initial development dependencies.
- Established modular project structure.

Status: Completed.

### Day 2 - Image Processing

- Implemented image loading.
- Implemented image resizing.
- Implemented grayscale conversion.
- Created reusable image processing components.
- Tested sample vehicle images.

Status: Completed.

### Day 3 - Image Enhancement

- Implemented image enhancement functionality.
- Improved image preprocessing capabilities.
- Tested image transformations.
- Organized processed image outputs.

Status: Completed.

### Day 4 - Image Validation

- Implemented image validation.
- Added image format verification.
- Added image dimension checks.
- Handled invalid and unreadable images.
- Tested multiple image input conditions.

Status: Completed.

### Day 5 - Image Processing Pipeline

- Integrated image validation.
- Integrated image preprocessing.
- Integrated image enhancement.
- Created a reusable image processing pipeline.
- Tested the integrated workflow.

Status: Completed.

### Day 6 - Dataset Collection and Analysis

- Collected the CarDD dataset.
- Analyzed COCO annotation files.
- Identified six damage categories.
- Analyzed dataset distribution.
- Verified availability of referenced images.
- Documented dataset information.

Status: Completed.

### Day 7 - Dataset Validation and YOLO Conversion

- Validated original COCO annotations.
- Verified image dimensions.
- Checked category IDs and image IDs.
- Validated bounding box coordinates.
- Converted COCO annotations into YOLO format.
- Generated 4000 YOLO label files.
- Converted 8740 damage annotations.
- Generated dataset configuration.
- Verified the converted YOLO dataset.

Validation errors: 0

Verification errors: 0

Status: Completed.

### Day 8 - Annotation Visualization

- Implemented bounding box visualization.
- Converted normalized YOLO coordinates into pixel coordinates.
- Applied category-specific annotation colors.
- Visualized training, validation and testing samples.
- Generated 13 annotated sample images.
- Generated a combined annotation summary.
- Visually inspected selected damage annotations.

Generated summary:

```text
data/processed/visualizations/annotation_summary.png
```

Status: Completed.

### Day 9 - YOLO Environment Setup

- Installed CPU-compatible PyTorch.
- Installed Torchvision.
- Installed Ultralytics.
- Resolved Windows DLL dependency issues.
- Downloaded YOLO11 Nano pretrained model.
- Verified model loading.
- Performed first pretrained model inference.
- Updated machine learning dependencies.
- Updated project licensing.

Status: Completed.

### Day 10 - First Custom Model Training

- Created a small smoke-test dataset.
- Selected samples covering six damage categories.
- Implemented custom YOLO training.
- Completed the first training epoch.
- Generated initial model checkpoints.
- Verified custom damage class names.
- Generated initial validation predictions.
- Identified limitations of minimal training.

Status: Completed.

### Day 11 - Configurable Training and Model Comparison

- Implemented YAML-based training configurations.
- Created reusable model training script.
- Added CPU pilot training profile.
- Prepared future GPU training profile.
- Completed three training epochs.
- Generated improved model checkpoints.
- Analyzed confusion matrix and predictions.
- Compared Day 10 and Day 11 models using the same validation dataset.

Status: Completed.

### Day 12 - Class Imbalance Analysis and Optimization

- Analyzed training and validation class distributions.
- Identified underrepresented damage categories.
- Calculated annotation distribution percentages.
- Implemented class-aware image selection.
- Created a training subset containing 282 images.
- Preserved the original validation dataset.
- Added balanced CPU training configuration.
- Trained a third experimental model.
- Compared three model checkpoints.
- Generated overall and per-class evaluation reports.
- Identified improvements and performance trade-offs.

Status: Completed.

---

## Development Environment

| Component | Configuration |
|---|---|
| Operating System | Windows 10 |
| Processor | Intel Core i7-7600U |
| RAM | 8 GB |
| Python | 3.11.9 |
| PyTorch | 2.16.0+cpu |
| Torchvision | 0.29.2+cpu |
| Ultralytics | 8.4.251 |
| Training Device | CPU |
| CUDA Available | No |

CPU-friendly training configurations are currently used because CUDA acceleration is unavailable.

---

## Object Detection Model

Model: YOLO11 Nano (YOLO11n)

Task: Object detection

Initial pretrained model information:

| Property | Value |
|---|---:|
| Layers | 181 |
| Parameters | 2624080 |
| GFLOPs | 6.7 |
| Original Pretrained Classes | 80 |
| Custom Damage Classes | 6 |

YOLO11n was selected for its lightweight architecture and suitability for initial CPU-based experiments.

Transfer learning is used to adapt the pretrained model to vehicle damage detection.

---

## First Pretrained Inference - Day 9

Input image:

```text
data/uploads/sample_car.jpg
```

Detection results:

| Metric | Result |
|---|---|
| Detected Object | Car |
| Detected Objects | 1 |
| Detection Confidence | 72.24% |
| Inference Time | 132.3 ms |
| Preprocessing Time | 7.6 ms |
| Postprocessing Time | 8.5 ms |

Prediction output:

```text
data/processed/predictions/first_prediction.jpg
```

This experiment verified the inference pipeline using the original pretrained model.

It did not measure custom vehicle damage detection accuracy.

---

## Day 10 - Smoke Test Training

### Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLO11n |
| Training Images | 64 |
| Validation Images | 16 |
| Epochs | 1 |
| Image Size | 320 |
| Batch Size | 2 |
| Device | CPU |
| Workers | 0 |
| Seed | 42 |

Training time: 34.53 seconds.

### Generated Model Checkpoints

```text
data/processed/training/day10_smoke/weights/best.pt
data/processed/training/day10_smoke/weights/last.pt
```

The smoke test verified that custom model training, validation, checkpoint generation and prediction visualization worked successfully.

The smoke-test model was not intended for reliable damage detection.

---

## Day 11 - CPU Pilot Training

### Training Configuration

| Parameter | Value |
|---|---|
| Training Profile | cpu_pilot |
| Model | YOLO11n |
| Training Fraction | 10% |
| Epochs | 3 |
| Image Size | 320 |
| Batch Size | 2 |
| Device | CPU |
| Workers | 0 |
| Seed | 42 |

Training time: 560.34 seconds.

### Epoch Performance

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| 1 | 36.47% | 12.97% | 14.54% | 10.23% |
| 2 | 63.87% | 20.99% | 26.10% | 20.69% |
| 3 | 65.19% | 23.53% | 28.23% | 22.90% |

### Training Loss Reduction

| Loss | Initial | Final |
|---|---:|---:|
| Box Loss | 1.69486 | 1.48148 |
| Classification Loss | 3.64207 | 2.52990 |
| DFL Loss | 1.61222 | 1.47105 |

### Model Checkpoints

```text
data/processed/training/cpu_pilot/weights/best.pt
data/processed/training/cpu_pilot/weights/last.pt
```

The CPU pilot model achieved improved validation performance compared with the initial smoke-test model.

---

## Day 12 - Class Imbalance Analysis

The original dataset was analyzed to identify unequal representation of damage categories.

### Training Dataset Distribution

| Category | Annotations | Images Containing Class | Percentage |
|---|---:|---:|---:|
| Dent | 1806 | 1242 | 29.08% |
| Scratch | 2560 | 1507 | 41.22% |
| Crack | 651 | 434 | 10.48% |
| Glass shatter | 475 | 469 | 7.65% |
| Lamp broken | 494 | 489 | 7.95% |
| Tire flat | 225 | 219 | 3.62% |

### Validation Dataset Distribution

| Category | Annotations | Percentage |
|---|---:|---:|
| Dent | 501 | 28.73% |
| Scratch | 728 | 41.74% |
| Crack | 177 | 10.15% |
| Glass shatter | 135 | 7.74% |
| Lamp broken | 141 | 8.08% |
| Tire flat | 62 | 3.56% |

### Observations

- Scratch is the most represented damage category.
- Tire flat is the least represented damage category.
- The training annotation imbalance ratio is approximately 11.38:1.
- Individual images may contain multiple damage categories.
- Image-level balancing does not guarantee perfectly equal annotation counts.
- Dataset imbalance is one of several factors affecting model performance.

Analysis report:

```text
data/processed/analysis/class_balance.csv
```

---

## Class-Aware Dataset Preparation

A reusable class-aware dataset preparation script was developed.

Script:

```text
scripts/prepare_balanced_dataset.py
```

### Sampling Strategy

- Select images from the original training split.
- Prioritize underrepresented damage categories.
- Preserve matching YOLO annotation files.
- Avoid selecting duplicate training images.
- Use a reproducible random seed.
- Preserve the complete original validation split.
- Generate a separate dataset configuration.

### Dataset Configuration

| Parameter | Value |
|---|---|
| Selected Training Images | 282 |
| Validation Images | 810 |
| Damage Categories | 6 |
| Random Seed | 42 |
| Sampling Method | Class-aware image selection |

Generated dataset:

```text
data/datasets/yolo_balanced/
```

The original dataset remains unchanged.

---

## Day 12 - Class-Aware Model Training

### Training Configuration

| Parameter | Value |
|---|---|
| Profile | balanced_cpu |
| Model | YOLO11n |
| Training Images | 282 |
| Validation Images | 810 |
| Epochs | 3 |
| Image Size | 320 |
| Batch Size | 2 |
| Device | CPU |
| Workers | 0 |
| Seed | 42 |

Total training time: 543.59 seconds.

### Training Performance

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| 1 | 30.86% | 19.43% | 13.08% | 9.08% |
| 2 | 65.71% | 23.64% | 25.69% | 19.92% |
| 3 | 45.70% | 24.86% | 26.95% | 20.47% |

### Generated Model Checkpoints

```text
data/processed/training/balanced_cpu/weights/best.pt
data/processed/training/balanced_cpu/weights/last.pt
```

The class-aware experiment achieved improved recall but reduced overall precision and mean average precision compared with the Day 11 model.

---

## Controlled Model Performance Comparison

All three experimental models were evaluated using the same original validation dataset containing 810 images.

Consistent evaluation settings were used.

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Day 10 - Smoke Test | 0.67% | 13.28% | 0.87% | 0.35% |
| Day 11 - CPU Pilot | 65.13% | 23.40% | 28.16% | 22.86% |
| Day 12 - Class-Aware | 45.62% | 24.86% | 26.89% | 20.40% |

### Per-Class Performance Comparison

The following values represent class-specific AP averaged over IoU thresholds from 0.50 to 0.95.

| Damage Category | Day 10 | Day 11 | Day 12 |
|---|---:|---:|---:|
| Dent | 0.5138% | 0.8824% | 0.9245% |
| Scratch | 0.0639% | 0.6727% | 0.4623% |
| Crack | 0.0005% | 0.0070% | 0.2060% |
| Glass shatter | 0.5094% | 66.7758% | 50.2231% |
| Lamp broken | 0.0354% | 15.7403% | 14.7333% |
| Tire flat | 0.9980% | 53.0987% | 55.8322% |

### Experimental Findings

The Day 12 model demonstrated:

- Improved overall recall.
- Improved dent detection AP.
- Improved crack detection AP.
- Improved tire flat detection AP.
- Reduced scratch detection AP.
- Reduced glass shatter detection AP.
- Reduced lamp broken detection AP.
- Reduced overall precision.
- Reduced overall mAP50 and mAP50-95.

Crack, dent and scratch detection remain particularly weak.

Class-aware sampling alone did not improve overall model performance under the current experimental conditions.

### Current Best Experimental Model

**Day 11 - CPU Pilot**

Selection criterion: Highest overall validation mAP50-95.

Best experimental checkpoint:

```text
data/processed/training/cpu_pilot/weights/best.pt
```

The Day 12 checkpoint is preserved for further experimentation.

Neither model is currently suitable for reliable real-world vehicle inspection.

### Evaluation Reports

```text
data/processed/evaluation/model_comparison.csv
data/processed/evaluation/per_class_comparison.csv
```

---

## Evaluation Metrics

### Precision

Measures the proportion of predicted detections that are correct.

### Recall

Measures the proportion of actual annotated objects that are successfully detected.

### Intersection over Union (IoU)

Measures the overlap between predicted and ground-truth bounding boxes.

### mAP50

Mean average precision across damage categories at an IoU threshold of 0.50.

### mAP50-95

Mean average precision across damage categories and IoU thresholds ranging from 0.50 to 0.95.

### Confusion Matrix

Helps identify correct classifications, incorrect classifications, missed detections and false-positive predictions.

These metrics measure object detection performance and should not be interpreted as a single classification accuracy percentage.

---

## Training Profiles

Training configurations are maintained in:

```text
configs/training.yaml
```

| Profile | Device | Epochs | Image Size |
|---|---|---:|---:|
| cpu_pilot | CPU | 3 | 320 |
| balanced_cpu | CPU | 3 | 320 |
| gpu_full | GPU | 50 | 640 |

The GPU training profile is prepared for future hardware and has not yet been executed.

---

## Installation and Setup

### Clone Repository

```powershell
git clone https://github.com/chiragshirodkar180-maker/AutoInspect-AI.git
cd AutoInspect-AI
```

### Create Virtual Environment

```powershell
py -3.11 -m venv .venv
```

### Activate Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install CPU Machine Learning Dependencies

```powershell
python -m pip install -r requirements-ml-cpu.txt
```

### Install Project Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Verify Dependencies

```powershell
python -m pip check
```

### Run Main Application

```powershell
python main.py
```

---

## Dataset Preparation Commands

Download the CarDD dataset separately and place it in the expected raw dataset directory before running these scripts.

### Analyze Dataset

```powershell
python scripts/analyze_dataset.py
```

### Validate Dataset

```powershell
python scripts/validate_dataset.py
```

### Convert COCO to YOLO

```powershell
python scripts/convert_coco_to_yolo.py
```

### Verify YOLO Dataset

```powershell
python scripts/verify_yolo_dataset.py
```

### Generate Dataset Configuration

```powershell
python scripts/create_dataset_config.py
```

---

## Annotation Visualization

### Generate Annotated Dataset Samples

```powershell
python scripts/visualize_dataset_samples.py
```

### Generate Annotation Summary

```powershell
python scripts/create_annotation_summary.py
```

---

## Model Environment Verification

```powershell
python scripts/test_yolo_model.py
python scripts/test_yolo_inference.py
```

---

## Smoke Test Training

```powershell
python scripts/prepare_smoke_dataset.py
python scripts/train_smoke_model.py
```

---

## CPU Pilot Training

### Verify Configuration

```powershell
python scripts/train_model.py --profile cpu_pilot --dry-run
```

### Train Model

```powershell
python scripts/train_model.py --profile cpu_pilot
```

---

## Class Imbalance Analysis

```powershell
python scripts/analyze_class_balance.py
```

---

## Prepare Class-Aware Dataset

```powershell
python scripts/prepare_balanced_dataset.py
```

---

## Class-Aware CPU Training

### Verify Configuration

```powershell
python scripts/train_model.py --profile balanced_cpu --dry-run
```

### Train Model

```powershell
python scripts/train_model.py --profile balanced_cpu
```

---

## Model Comparison

After generating all three experimental model checkpoints:

```powershell
python scripts/compare_models.py
```

This script evaluates the models using consistent validation settings and generates overall and per-class comparison reports.

---

## Future GPU Training

The GPU profile configuration can be inspected using:

```powershell
python scripts/train_model.py --profile gpu_full --dry-run
```

GPU training will require compatible hardware and an appropriate CUDA-enabled PyTorch installation.

A successful configuration dry run does not confirm CUDA availability.

---

## Current Features

- Image loading and processing.
- Image validation.
- Image enhancement.
- Integrated preprocessing pipeline.
- Dataset analysis.
- COCO annotation validation.
- COCO to YOLO conversion.
- YOLO dataset verification.
- Bounding box visualization.
- Annotation summary generation.
- Pretrained YOLO inference.
- Custom object detection training.
- Configuration-based training.
- CPU-friendly training profiles.
- Model checkpoint generation.
- Controlled model comparison.
- Class imbalance analysis.
- Class-aware dataset sampling.
- Per-class performance evaluation.

---

## Current Limitations

- Training is limited by available CPU resources.
- Experimental models use small training subsets.
- Models have been trained for very few epochs.
- Small and visually subtle damage types remain difficult to detect.
- Dataset categories have unequal representation.
- Overall recall remains limited.
- Damage severity estimation is not implemented.
- Service recommendation functionality is not implemented.
- Full GPU training is pending.
- Final testing on the reserved test dataset is pending.
- Production deployment is pending.

---

## Upcoming Development

- Analyze bounding box dimensions.
- Investigate small damage detection challenges.
- Evaluate input image resolution requirements.
- Improve damage detection performance.
- Optimize training configurations.
- Perform full-dataset GPU training.
- Evaluate model generalization.
- Implement damage severity analysis.
- Develop automated service recommendations.
- Implement backend APIs.
- Develop user interface.
- Generate vehicle inspection reports.
- Perform final system testing.
- Prepare deployment and project documentation.

---

## Project Roadmap

- [x] Project initialization
- [x] Development environment setup
- [x] Image processing
- [x] Image enhancement
- [x] Image validation
- [x] Integrated preprocessing pipeline
- [x] Dataset collection
- [x] Dataset analysis
- [x] Dataset validation
- [x] COCO to YOLO conversion
- [x] Annotation visualization
- [x] YOLO environment setup
- [x] Pretrained inference
- [x] Smoke test training
- [x] Configurable CPU pilot training
- [x] Controlled model comparison
- [x] Class imbalance analysis
- [x] Class-aware training experiment
- [ ] Small damage analysis
- [ ] Full-dataset model training
- [ ] Final model optimization
- [ ] Damage severity estimation
- [ ] Automated service recommendations
- [ ] Backend development
- [ ] User interface development
- [ ] Inspection report generation
- [ ] Final testing
- [ ] Deployment

---

## Documentation

Dataset documentation:

[docs/dataset.md](docs/dataset.md)

Model documentation:

[docs/model.md](docs/model.md)

---

## Dataset Privacy and Repository Management

Large datasets, downloaded model weights, generated training checkpoints, temporary files and processed images are excluded from Git tracking.

Dataset usage and redistribution remain subject to the original CarDD licensing requirements.

---

## Developer

**Chirag Shirodkar**

Diploma in Computer Science

Project: AutoInspect AI

GitHub:

https://github.com/chiragshirodkar180-maker

---

## License

This project is licensed under the GNU Affero General Public License version 3 (AGPL-3.0-only).

See [LICENSE](LICENSE) for the complete license terms.

Earlier MIT-licensed releases retain their original license permissions. The previous license and copyright notice are preserved in [LICENSE-MIT-legacy](LICENSE-MIT-legacy).

Ultralytics models, third-party libraries and datasets remain subject to their applicable licenses.

Ultralytics licensing information:

https://www.ultralytics.com/license

---

**AutoInspect AI — Building Intelligent Vehicle Inspection Through Artificial Intelligence.**