# AutoInspect AI

### Intelligent Vehicle Damage Detection, Classification and Automated Service Recommendation System

AutoInspect AI is an artificial intelligence and computer
vision project designed to detect vehicle damage from
images, classify damage types, estimate damage severity,
and generate automated service recommendations.

The project is being developed as a 90-day computer science
capstone. The current milestone focuses on dataset preparation,
experimental YOLO training and controlled model evaluation.
Damage severity, repair recommendations, report generation
and the final inspection application are planned features.

## Project Objectives

- Automate vehicle damage inspection.
- Detect and classify vehicle damage.
- Estimate damage severity.
- Generate service and repair recommendations.
- Generate digital vehicle inspection reports.
- Reduce manual inspection effort.

## Project Status

**Under Development - Day 34 of 90 Completed**

| Milestone | Status |
|-----------|--------|
| Project environment and architecture | Completed |
| Image validation and preprocessing | Completed |
| CarDD dataset analysis, validation and conversion | Completed |
| Annotation visualization | Completed |
| Pretrained model setup and inference | Completed |
| Custom training pipeline verification | Completed |
| CPU pilot and class-aware training experiments | Completed |
| Controlled model comparison | Completed |
| Bounding box size and resolution analysis | Completed |
| Fixed-threshold detection error analysis | Completed |
| Class-wise error visualization | Completed |
| Confidence threshold sweep and visualization | Completed |
| Higher-resolution CPU pilot training | Completed |
| Controlled 2 x 2 training-resolution comparison and visualization | Completed |
| Increased-coverage CPU pilot training and controlled comparison | Completed |
| Extended six-epoch CPU pilot and controlled duration comparison | Completed |
| Learning curve and loss analysis (seven charts) | Completed |
| Controlled detection diagnostics and twelve-threshold comparison | Completed |
| Seven diagnostic visualization charts | Completed |
| Reduced-scale augmentation training and controlled evaluation | Completed |
| Seven augmentation and learning-curve charts | Completed |
| Day 21 controlled confidence threshold optimization | Completed |
| Eight confidence optimization charts | Completed |
| Day 22 weak-class failure and crack geometry diagnostics | Completed |
| Seven weak-class failure charts | Completed |
| Day 23 training dataset representation audit | Completed |
| Seven training dataset representation charts | Completed |
| Day 24 same-budget class-aware subset optimization | Completed |
| Seven class-aware subset charts and manifest verification | Completed |
| Day 25 controlled retraining on Day 24 subset | Completed |
| Four matched checkpoint evaluations and seven comparison charts | Completed |
| Day 26 controlled fixed-confidence checkpoint diagnostics | Completed |
| Twelve confidence, paired-transition and geometry charts | Completed |
| Day 27 training-only crack annotation audit | Completed |
| AI-assisted provisional review of 48 crack annotations and nine charts | Completed |
| Day 28 targeted AI-assisted crack review and dataset integrity verification | Completed |
| Nine analysis reports and eight statistical visualization charts | Completed |
| Day 29 same-budget crack-focused subset optimization | Completed |
| Day 29 manifest verification, six CSV reports and eight charts | Completed |
| Day 30 controlled crack-focused retraining and evaluation | Completed |
| Day 30 six checkpoint evaluations, 116 reproducibility checks and eight charts | Completed |
| Day 31 controlled three-checkpoint confidence diagnostics (4,860 calls, 12 thresholds) | Completed |
| Day 31 paired geometry/error analysis, 1,680 historical count checks and fifteen charts | Completed |
| Day 32 exact class-specific confidence planning (five policies, six certified optima) | Completed |
| Day 32 full direct verification (4,860 inference calls, 23,490 rematches, 1,134 count checks) | Completed |
| Day 32 statistical validation and fifteen confidence policy charts | Completed |
| Day 33 weak-class localization and persistent failure audit (52,320 GT events) | Completed |
| Day 33 eight verified CSV reports, one settings record and twelve charts | Completed |
| Day 34 controlled locked-policy 480px versus 640px inference | Completed |
| Day 34 630 count checks, 26,160 GT-event checks, 18 CSVs and 14 charts | Completed |

| Independent human annotation review and verified corrections | Pending |

| Full-dataset training | Pending |
| Independent test-set evaluation | Pending |
| Damage severity and service recommendation | Planned |
| Final application and inspection reports | Planned |

The current best experimental checkpoint by validation mAP50-95
is the Day 20 YOLO11n CPU pilot trained at 480 pixels with 20%
coverage, six epochs and scale augmentation 0.1, evaluated at
480 pixels. It achieved 34.05% mAP50-95, 43.62% mAP50 and
5.1501% weak-class mean AP50-95. Precision fell to 44.58%,
so Day 18 remains an important higher-precision reference.
These are experimental results, not a production-ready detector.
Day 21 identified the Day 20 checkpoint evaluated at 480px
and confidence 0.20 as the best tested diagnostic operating
point: 33.60% pooled F1 and 17.14% weak-class recall.
At 320px, Day 20 best tested F1 declined relative to Day 18.
These pooled diagnostic metrics are separate from AP/mAP;
independent test evaluation and reliable crack detection remain pending.

Day 22 found 30/177 correct crack matches at confidence 0.01
with 1442 crack false positives; 147 cracks never matched at any
tested threshold. Crack recall was zero at 0.20 and 0.25, and
none of the 84 thin weak-class targets matched at 0.25.

Day 23 reconstructed the 563-image pilot candidate subset from the
current training split and installed loader. Annotation coverage was
16.50% for dent, scratch and crack combined, compared with 30.40%
for the other classes. No model training, inference or split changes
were performed.

Day 24 created a verified class-aware training manifest of 563 unique
images (19.99% of the training split). Weak-class annotation coverage
increased from 16.50% to 19.99%, with all six class annotation coverages
between 19.97% and 20.04%. No model was trained or evaluated on Day 24.

Day 25 trained a fresh six-epoch model on that same-budget subset.
At 480px, precision rose from 44.58% to 60.51% and weak-class mean
AP50-95 from 5.1501% to 5.9339%, but overall mAP50-95 declined from
34.05% to 31.59%, and crack AP50-95 fell to 0.5779%. Day 20 remains
the best overall checkpoint; Day 25 is retained for weak-class research.
All 58 historical baseline checks matched. The reserved test set remains unused.

Day 26 compared the Day 20 sorted-subset checkpoint and the Day 25
class-aware checkpoint at 320px and 480px on the same 810 validation
images and 1,744 annotations. No retraining was performed. At confidence
0.25, pooled weak-class recall rose from 9.18% to 12.16% at 320px and
14.15% to 16.29% at 480px. Improvements in dent and scratch recall did
not resolve crack detection; Day 25 matched zero cracks at 0.20 and
0.25 at either resolution. Pooled F1 at 480px and confidence 0.25
fell from 33.48% to 33.03%. Day 20 / 480px / confidence 0.20 remains
the best tested pooled-F1 operating point (33.60%), while Day 25
at the same setting reached 33.33% F1 and 18.92% weak-class recall.
These are validation diagnostics, not mAP scores or deployment guarantees.

Day 27 completed a read-only crack annotation audit on the original
training split: 651 crack annotations in 434 images. At nominal 480px,
268 (41.17%) are small, thin or both. At the same 563-image budget,
Day 24 contains 130 crack annotations compared with Day 20's 109.
The AI-assisted provisional stratified review of 48 annotations found
34 visually acceptable and 14 needing further inspection. Nine
statistical charts were generated and reviewed. These findings are
descriptive and do not establish a dataset-wide error rate or the
cause of poor crack detection. No labels, weights or splits changed.
The best experimental checkpoint and operating points remain unchanged.

Day 28 followed up 20 selected crack annotations in 20 training images
(14 priority, six comparison). Seven were accepted provisionally and 13
require further inspection. Day 27 vs. Day 28 decision agreement was
85% for accept/further-review and 80% after five-category harmonization.
Nine analysis reports and eight charts were generated; the original
training label digest and source subset manifests matched. This is
AI-assisted targeted review, not independent human verification or a
dataset-wide annotation error estimate. No labels, weights or splits
changed and no new model-performance metrics were produced.

Day 29 created a crack-focused 563-image candidate subset from Day 24
without modifying original training labels. Crack annotation coverage
increased from 19.97% (130/651) to 35.02% (228/651); small or thin
crack labels increased from 54 to 103, and all five noncrack raw
class counts remained equal to Day 24. The candidate retains 527
Day 24 images and replaces 36. Ten local output files and eight
charts were generated and reviewed. No model training, inference
or validation/test scanning occurred; the Day 20 model remains
the overall experimental baseline.

Day 30 completed fresh six-epoch crack-focused CPU training on the
verified Day 29 list; six matched evaluations were completed.
Day 30 / 320px achieved the best crack AP50-95 (2.3005%) and
Day 30 / 480px achieved the best weak-class mean AP50-95 (6.4912%)
in the three-checkpoint comparison. At 480px, Day 30 recall was
49.76% and mAP50 was 45.59%, but mAP50-95 (33.7150%) remains below
Day 20 (34.0500%). All 116 historical checks matched; eight charts
were generated. Original labels and historical checkpoints were
preserved and no test evaluation occurred.

Day 31 completed matched fixed-confidence diagnostics across Day 20,
Day 25 and Day 30 at 320px and 480px. Day 30 / 480px led tested
pooled F1 (35.20% at confidence 0.25) and crack F1 (15.19% at 0.10).
All 1,680 historical count checks matched and 15 charts completed.
At 0.10, 24/177 cracks matched with 115 false positives; small and
thin cracks remain weak. Day 20 remains the overall mAP50-95 leader.
These results are validation-only, not independent test performance.

Day 32 planned and directly verified five post-NMS confidence policies
on the original validation split. Across 810 images, three checkpoints
and two evaluation resolutions, 4,860 inference calls and 23,490
rematches confirmed all 1,134 new count checks with zero differences.
All six finite-grid pooled-F1 optimizer certificates ended at zero
integer residual. Day 30 / 480px achieved 36.09% best pooled F1
(+0.89 pp over the best global policy), 48.63% best macro F1
(classwise policy), and 15.19% best crack F1 (crack override and
classwise policies). The pooled-optimal vector recovered 17/177
cracks with 56 FP; the crack-F1-leading policies recovered 24/177
with 115 FP. All fifteen charts generated successfully. No new
checkpoint, labels, AP/mAP evaluation or reserved-test results;
thresholds remain research candidates, not production defaults.

Day 33 audited the remaining weak-class failures using saved
Day 32 reports only. In Day 30 / 480px, 1,043/1,406 weak
annotations (74.18%) never matched correctly under the five
verified policies; 732 were persistently unpaired missed GT.
For cracks, 153/177 (86.44%) never matched. Classwise F1
correctly matched 5/142 small-or-thin weak annotations versus
358/1,264 neither-small-nor-thin annotations. Eight CSVs
(13,926 rows) and twelve charts were generated and verified.
No new inference, training, labels, weights or test evaluation.

Day 34 compared 480px and 640px using the three retained checkpoints
and their locked Day 32 480px policies. All 15 pooled/macro F1
comparisons regressed and all 15 FP counts increased at 640px.
Day 30 / 480px pooled optimal retains 36.09% F1 versus 31.54%
at 640px. All 630 count checks and 26,160 GT-event checks reproduced;
18 CSVs (67,734 rows) and 14 charts completed. No new AP/mAP, training,
label, weight, threshold or reserved-test changes.

## Technology Stack

### Programming Language
- Python 3.11.9

### Image Processing and Artificial Intelligence
- OpenCV
- Pillow
- PyTorch
- Torchvision
- Ultralytics YOLO
- YOLO11n
- NumPy
- Matplotlib (statistical visualization)
- PyYAML (configuration files)

### Backend and User Interface (Planned Integration)
- FastAPI
- Uvicorn
- Streamlit

### Database and Reporting (Planned Integration)
- SQLite
- SQLAlchemy
- ReportLab

### Development Tools
- Visual Studio Code
- Git
- GitHub

## Project Architecture

The following tree summarizes the source layout and the
main local directories produced during development.

```text
AutoInspectAI/
    app/
        api/
        core/
        models/
        services/
            image_processor.py
            image_enhancer.py
            image_validator.py
            image_pipeline.py
        utils/
    configs/
        training.yaml
    data/
        uploads/
        processed/
            enhanced/
            pipeline/
            visualizations/
            predictions/
            training/
                day10_smoke/
                cpu_pilot/
                balanced_cpu/
                cpu_pilot_480/
                cpu_pilot_480_20pct/
                cpu_pilot_480_20pct_6epochs/
                cpu_pilot_480_20pct_6epochs_scale01/
                cpu_pilot_480_20pct_6epochs_scale01_class_aware/
            analysis/
            evaluation/
        datasets/
            raw/
                CarDD_release/
            yolo/
            yolo_smoke/
            yolo_balanced/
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
        analyze_class_balance.py
        prepare_balanced_dataset.py
        analyze_bounding_boxes.py
        visualize_bounding_box_analysis.py
        evaluate_input_resolution.py
        analyze_detection_errors.py
        visualize_detection_errors.py
        evaluate_confidence_thresholds.py
        visualize_confidence_thresholds.py
        compare_training_resolutions.py
        visualize_training_resolutions.py
        compare_training_coverage.py
        visualize_training_coverage.py
        compare_training_duration.py
        visualize_training_duration.py
        compare_detection_diagnostics.py
        visualize_detection_diagnostics.py
        compare_scale_augmentation.py
        visualize_scale_augmentation.py
        compare_confidence_optimization.py
        visualize_confidence_optimization.py
        analyze_weak_class_failures.py
        visualize_weak_class_failures.py
        audit_training_dataset.py
        visualize_training_dataset_audit.py
        create_class_aware_subset.py
        visualize_class_aware_subset.py
        train_class_aware_model.py
        compare_class_aware_training.py
        visualize_class_aware_training.py
        compare_class_aware_confidence.py
        visualize_class_aware_confidence.py
        audit_crack_annotations.py
        visualize_crack_annotation_audit.py
        prepare_crack_review_verification.py
        analyze_crack_review_verification.py
        visualize_crack_review_verification.py
        create_crack_focused_subset.py
        visualize_crack_focused_subset.py
        train_crack_focused_model.py
        compare_crack_focused_training.py
        visualize_crack_focused_training.py
        compare_crack_focused_confidence.py
        visualize_crack_focused_confidence.py
        optimize_class_specific_confidence.py
        verify_class_specific_confidence.py
        visualize_class_specific_confidence.py
        analyze_weak_class_localization.py
        visualize_weak_class_localization.py
        compare_higher_resolution_inference.py
        visualize_higher_resolution_inference.py
    tests/
    main.py
    requirements.txt
    requirements-ml-cpu.txt
    .gitignore
    LICENSE
    LICENSE-MIT-legacy
    README.MD
```

Local datasets, generated artifacts, model checkpoints and
the virtual environment are not distributed through Git.
The listed planned application folders are not evidence
that the API, dashboard or database is already implemented.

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
- Reproducible smoke-test dataset preparation.
- Initial custom six-class YOLO model training.
- Configurable CPU and GPU training profiles (GPU untested).
- Dry-run training configuration validation.
- CPU pilot training.
- Class imbalance analysis and class-aware image sampling.
- Class-aware CPU training.
- Controlled overall and per-class model comparison.
- Small and thin bounding box analysis.
- Statistical bounding box visualizations.
- Input resolution evaluation at 320, 480 and 640 pixels.
- Inference speed and model performance comparison.
- Detection error diagnostics with one-to-one bounding box matching.
- Overall, class-wise, per-image and event-level error reports.
- Annotated detection failure examples.
- Statistical visualization of precision, recall and detection errors.
- Controlled confidence threshold evaluation across eight settings.
- Pooled F1 and weak-class recall comparison.
- Confidence threshold visualization and validation operating-point selection.
- Higher-resolution 480px CPU pilot training.
- Controlled 2 x 2 checkpoint and evaluation resolution comparison.
- Class-wise AP, weak-class AP and training-effect visualization.
- Increased-coverage 20% CPU training profile.
- Controlled 2 x 2 training-coverage comparison and effect visualization.
- Extended six-epoch CPU pilot training.
- Controlled 2 x 2 training-duration comparison.
- Epoch-wise metric and training/validation loss visualization.
- Controlled 2 x 2 checkpoint detection diagnostics.
- Twelve-threshold evaluation, fixed-confidence errors and best tested pooled-F1 selection.
- Seven diagnostic comparison and operating-point charts.
- Reduced scale augmentation CPU training and controlled comparison.
- Seven augmentation, learning-curve and loss charts.
- Day 21 controlled confidence optimization and eight diagnostic charts.

- Day 22 weak-class failure analysis, size-stratified recall and crack recovery.
- Day 23 train-only subset representation audit and seven coverage charts.
- Day 24 deterministic same-budget class-aware subset and seven coverage charts.
- Day 25 matched-budget retraining, controlled checkpoint comparison and seven training/evaluation charts.
- Day 26 controlled confidence, paired crack, and weak-class geometry comparison with twelve charts.
- Day 27 training-only crack annotation audit, stratified provisional review and nine statistical charts.
- Day 28 seeded local review packet, AI-assisted annotation follow-up, decision verification, nine reports and eight statistical charts.
- Day 29 deterministic same-budget crack-focused selection, verified manifest and dataset configuration, six CSV reports and eight statistical charts.
- Day 30 controlled crack-focused YOLO11n training, six matched validations, historical reproducibility checks and eight statistical charts.
- Day 31 controlled three-checkpoint confidence sweep, paired crack transitions, geometry/error diagnostics, exact historical count verification and fifteen statistical charts.
- Day 32 exact finite-grid confidence policy optimization, fresh direct verification, 1,134 zero-difference count checks, paired analysis and fifteen statistical charts.
- Day 33 report-only failure partition, geometry-stratified recall, assigned-pair overlaps, class matrices, paired transitions, persistent failure patterns and twelve verified charts.
- Day 34 controlled higher-resolution inference, locked-policy comparison, reproducibility checks, paired detection and timing diagnostics, and fourteen verified charts.


- Seven weak-class and crack diagnostic charts.

## Dataset Information

Dataset: Car Damage Detection Dataset (CarDD)

Source: https://cardd-ustc.github.io/

| Dataset Split | Images | Annotations |
|---------------|--------|-------------|
| Training | 2816 | 6211 |
| Validation | 810 | 1744 |
| Testing | 374 | 785 |
| Total | 4000 | 8740 |

- Original annotation format: COCO.
- Converted annotation format: YOLO object detection.
- YOLO label files: 4000.
- Number of damage categories: 6.
- Detected dataset validation errors: 0.
- Detected YOLO verification errors: 0.

The dataset's original splits and annotations are preserved.
The 374-image test split remains reserved for independent
final model evaluation.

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
- Verified the initial Python program.
- Established the project README and version control workflow.

### Day 2 - Project Architecture

- Created a modular folder structure.
- Installed required Python libraries.
- Created requirements.txt.
- Verified library imports.
- Established data/uploads and data/processed directories.
- Prepared service modules and future application components.

### Day 3 - Image Preprocessing

- Implemented image loading.
- Extracted image dimensions and channels.
- Implemented image resizing.
- Implemented grayscale conversion.
- Saved processed images.
- Implemented app/services/image_processor.py.
- Resized the sample from 800 x 600 to 640 x 480 pixels.

### Day 4 - Advanced Image Processing

- Implemented Gaussian blur.
- Implemented Canny edge detection.
- Implemented CLAHE contrast enhancement.
- Implemented brightness and contrast adjustment.
- Created a reusable image enhancement module.
- Implemented app/services/image_enhancer.py.
- Generated six enhanced sample images.

### Day 5 - Automated Image Pipeline

- Implemented image format validation.
- Added file size and dimension validation.
- Added exception handling.
- Created an automated image preprocessing pipeline.
- Tested valid and invalid image inputs.
- Implemented ImageValidator and ImagePipeline services.
- Generated two basic and six enhanced images per successful run.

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
- Preserved the previous MIT license notice.

### Day 10 - First Custom YOLO Training

- Created a reproducible 80-image smoke-test dataset
  (64 training images and 16 validation images).
- Preserved all six damage classes.
- Implemented prepare_smoke_dataset.py.
- Implemented train_smoke_model.py.
- Completed one YOLO11n training epoch on the CPU.
- Verified data loading, training, validation and checkpoint saving.
- Generated best.pt, last.pt, results.csv and evaluation plots.
- Verified that the custom checkpoint contains six damage classes.
- Identified weak detection performance and incorrect classifications.

The smoke-training pipeline completed in 34.53 seconds.
Its purpose was pipeline verification rather than reliable
damage detection.

### Day 11 - Configurable Training and CPU Pilot Experiment

- Created configs/training.yaml.
- Implemented the train_model.py command-line interface.
- Configured cpu_pilot and gpu_full training profiles.
- Implemented dry-run configuration checking.
- Trained YOLO11n using 10% of the original training images.
- Completed three CPU training epochs.
- Evaluated the full 810-image validation split.
- Generated checkpoint, loss and metric reports.
- Analyzed the normalized confusion matrix.
- Implemented compare_models.py.
- Evaluated Day 10 and Day 11 checkpoints under common settings.
- Identified the Day 11 checkpoint as the stronger baseline.

The CPU pilot training pipeline completed in 560.34 seconds.

### Day 12 - Class Imbalance and Class-Aware Training

- Analyzed the training and validation class distributions.
- Implemented analyze_class_balance.py.
- Generated a class balance report.
- Implemented prepare_balanced_dataset.py.
- Selected 282 distinct training images using class-aware sampling.
- Preserved the original 810-image validation split.
- Added the balanced_cpu training profile.
- Completed three CPU training epochs.
- Compared the Day 10, Day 11 and Day 12 checkpoints.
- Compared class-wise AP50-95 values.
- Retained the stronger overall Day 11 checkpoint.

The class-aware training pipeline completed in 543.59 seconds.
Some class AP values and recall improved, but overall
validation mAP50-95 decreased.

### Day 13 - Bounding Box Analysis and Input Resolution Evaluation

- Analyzed 3626 training and validation images.
- Analyzed all 7955 annotations in those splits.
- Calculated bounding box widths, heights and areas.
- Estimated projected box sizes at 320, 480 and 640 pixels.
- Identified small and thin damage bounding boxes.
- Investigated the difficulty of detecting cracks.
- Implemented analyze_bounding_boxes.py.
- Implemented visualize_bounding_box_analysis.py.
- Generated three statistical charts and two analysis CSV files.
- Installed and verified Matplotlib 3.11.2.
- Implemented evaluate_input_resolution.py.
- Evaluated the same Day 11 checkpoint at three resolutions.
- Compared overall and class-wise detection metrics.
- Compared inference time and total evaluation duration.
- Selected 320 pixels as the best evaluated resolution
  for the current checkpoint by validation mAP50-95.

No additional model training was performed on Day 13.
The independent test split remained reserved.

### Day 14 - Detection Error Analysis and Visualization

- Verified the Day 11 CPU pilot checkpoint and original validation data.
- Implemented analyze_detection_errors.py.
- Compared predictions with ground-truth boxes at fixed thresholds.
- Evaluated 810 validation images containing 1744 annotations.
- Generated 684 predictions, including 195 correctly matched detections.
- Identified 489 false positives and 1549 false negatives.
- Analyzed classification failures, localization failures and missed objects.
- Identified weak detection of dents, scratches and cracks.
- Identified overprediction of glass shatter and tire flat.
- Generated four CSV reports and a diagnostic configuration JSON.
- Generated 18 annotated error example images.
- Implemented visualize_detection_errors.py.
- Generated five statistical charts.

The diagnostic run completed in 73.84 seconds on CPU.
No new model training was performed, and the independent
test dataset remained reserved.

### Day 15 - Confidence Threshold Evaluation and Visualization

- Implemented evaluate_confidence_thresholds.py.
- Reused the Day 14 diagnostic matching method.
- Evaluated 810 validation images and 1744 annotations at eight confidence thresholds.
- Verified that confidence 0.25 reproduced the Day 14 baseline counts.
- Compared pooled precision, recall, F1 and detection counts.
- Investigated recall for all six damage categories, especially dents, scratches and cracks.
- Identified confidence 0.50 as the best tested pooled-F1 operating point (16.62%).
- Generated two CSV summaries and one experiment configuration JSON.
- Implemented visualize_confidence_thresholds.py and generated five statistical charts.
- Confirmed that threshold adjustment alone does not resolve the weak-class detection problem.

The sweep took 79.57 seconds on CPU. No model weights or
dataset annotations were changed. The test split remained
reserved.

### Day 16 - Higher-Resolution Training and Evaluation

- Added cpu_pilot_480 without removing earlier profiles.
- Trained YOLO11n from the original pretrained weights at 480px.
- Preserved seed, training fraction, epochs and other training settings.
- Verified that only image size and output naming changed in args.yaml.
- Completed three CPU epochs and saved best.pt and last.pt.
- Compared Day 11 and Day 16 checkpoints at both 320px and 480px.
- Evaluated the original 810 validation images and 1744 annotations.
- Generated four overall and 24 per-class evaluation results.
- Generated five training-resolution charts.
- Selected Day 16 at 480px as the highest overall validation mAP50-95
  configuration; Day 16 at 320px had the highest weak-class mean AP
  and lowest measured inference time.
- Preserved all previous checkpoints and the independent test split.

Training took 1059.30 seconds; the four controlled validation
runs took 347.12 seconds in total. Subtle damage detection
remains a major limitation.

### Day 17 - Increased Training Dataset Coverage

- Added cpu_pilot_480_20pct while preserving previous profiles.
- Increased the original training fraction from 10% to 20%.
- Trained YOLO11n at 480px for three CPU epochs.
- Verified that only fraction and output naming changed in args.yaml.
- Verified best.pt and last.pt.
- Compared Day 16 and Day 17 checkpoints at 320px and 480px.
- Implemented compare_training_coverage.py and visualize_training_coverage.py.
- Generated four overall, 24 class-wise and 22 effect records.
- Generated and reviewed five statistical comparison charts.
- Selected Day 17 at 480px by validation mAP50-95 (29.59%).
- Preserved earlier checkpoints and the independent test split.

Training completed in 1348.66 seconds. At 480px,
mAP50-95 improved by 6.04 percentage points
(25.65% relative); all six class AP50-95 values improved.
Recall increased while precision decreased. Weak damage
detection remains a major limitation.

### Day 18 - Extended Training Duration

- Added cpu_pilot_480_20pct_6epochs while preserving earlier profiles.
- Increased planned training from three to six epochs at 480px with 20% coverage.
- Verified the saved argument differences (epochs, name, save_dir).
- Completed six CPU epochs in 2531.02 seconds and verified both checkpoints.
- Compared Day 17 and Day 18 at 320px and 480px on the original validation split.
- Generated 4 overall, 24 per-class and 22 duration-effect records.
- Generated seven comparison and learning-curve charts and analyzed losses.
- Selected Day 18 at 480px (33.89% validation mAP50-95).
- Preserved all previous checkpoints and the independent test split.

### Day 20 - Reduced Scale Augmentation

- Reduced scale augmentation from 0.5 to 0.1 at otherwise matching saved training settings.
- Completed six CPU training epochs at 480px with 20% training coverage and verified best.pt and last.pt.
- Evaluated both checkpoints at 320px and 480px on the unchanged original validation split.
- Generated 4 overall, 24 class-wise and 22 scale-effect records and seven charts.
- Day 20 / 480px: 34.05% mAP50-95 and 5.1501% weak-class mean AP50-95.
- All three weak classes improved at 480px, but precision decreased from 65.33% to 44.58%.
- Preserved the Day 18 checkpoint and independent reserved test split.

### Day 21 - Controlled Confidence Optimization

- Compared Day 18 and Day 20 at 320px and 480px on the full validation split.
- Evaluated twelve confidence thresholds per case; historical Day 19 baseline matched.
- Generated and reviewed eight confidence optimization charts.
- Best tested candidate: Day 20 / 480px / confidence 0.20,
  with pooled F1 33.60% and weak-class recall 17.14%.
- At 480px and confidence 0.25, Day 20 achieved 43 more correct matches
  and 58 fewer false positives; performance at 320px remained mixed.
- Preserved dataset splits and training checkpoints; no retraining.

### Day 22 - Weak-Class Failure and Crack Detection Analysis

- Day 22: audited weak-class detection failures using the Day 20 checkpoint
  at 480px across five confidence thresholds; Day 21 baseline matched.
- Verified 8720 per-annotation records, 200 size-stratified records,
  177 crack transitions and seven visualization charts.
- Crack recall reached 16.95% at confidence 0.01, with 1442 false
  positive crack predictions; it was zero at 0.20 and 0.25.
- Only 30 of 177 cracks were correctly matched at any tested threshold.
- None of the 84 thin weak-class annotations was correctly matched
  at confidence 0.25; size alone does not explain crack failures.
- No retraining, new dataset subsets or label changes; reserved test split preserved.

### Day 23 - Training Dataset Representation Audit

- Day 23 training-only representation audit completed: 563 / 2,816
  candidate images, 1,191 / 6,211 annotation rows.
- Verified current sorted-path truncation rule and manifest SHA256.
- Weak-class annotation coverage 16.50%, other-class coverage 30.40%.
- Seven training representation charts generated and reviewed.
- No retraining, inference, label changes or validation/test scans.

### Day 24 - Class-Aware Training Subset Selection

- Day 24 same-budget class-aware subset completed: 563 unique training
  images, 1,242 raw annotations and 1,003 weak-class rows.
- Compared sorted-path, seeded random and optimized subsets; accepted
  108 of 100,000 swap proposals (seed 42).
- All six annotation coverages within 19.97%-20.04%; weak-class
  coverage improved from 16.50% to 19.99%.
- Representation objective 0.002448, compared with 12.194780 (sorted)
  and 0.322824 (random); not a model performance metric.
- Verified manifest digest and installed loader image count.
- Seven class-aware subset charts generated and reviewed.
- No training or inference performed; original splits preserved.

### Day 25 - Controlled Class-Aware Training and Evaluation

- Day 25 trained a fresh YOLO11n checkpoint on the verified Day 24 list
  of 563 images, matching the Day 20 CPU training settings except dataset,
  fraction and run/output naming.
- Four checkpoint evaluations (Day 20 and Day 25 at 320px and 480px)
  used the original 810-image validation split with 1,744 annotations.
- All 58 historical baseline metric checks matched (maximum delta
  0.000000 percentage points as reported).
- At 480px, weak-class mean AP50-95 rose from 5.1501% to 5.9339%,
  primarily due to dent AP; overall mAP50-95 declined from 34.0500% to
  31.5857%, and crack AP50-95 fell from 1.1959% to 0.5779%.
- Day 20 remains the leading overall validation mAP50-95 checkpoint;
  Day 25 is a separate weak-class candidate, not a replacement.
- Seven comparison and learning-curve charts generated and reviewed.
- Original validation and reserved test splits preserved; independent
  test-set evaluation remained pending at the end of Day 25.

### Day 26 - Controlled Class-Aware Confidence Comparison

- Day 26 compared Day 20 and Day 25 at 320px and 480px on the
  original validation set; 12 confidence settings per case and
  five detailed thresholds. Twelve charts were generated and reviewed.
- At confidence 0.25, weak-class recall increased from 9.18% to
  12.16% at 320px and from 14.15% to 16.29% at 480px.
- In the Day 26 comparison, Day 20 / 480px achieved the highest tested pooled F1 (33.60% at
  confidence 0.20). Day 25 / 480px reached 33.33% pooled F1 and
  18.92% pooled weak-class recall at the same confidence.
- Day 25 failed to correctly match any crack at fixed confidence
  0.20 or 0.25 at either resolution. No small or thin weak-class
  annotation was matched at confidence 0.25 by Day 25.
- Independent test evaluation, full-dataset training and reliable
  weak-class detection remain pending.

### Day 27 - Crack Annotation Quality Audit

- Day 27 completed a read-only training crack annotation audit across
  651 crack annotations in 434 images; full training counts were 2,816
  images and 6,211 annotations.
- Small or thin crack boxes: 268 / 651 (41.17%) at the nominal 480px
  projection. Day 24 captured 130 crack boxes versus Day 20's 109
  at the same 563-image budget.
- Audited eight geometric/overlap indicators and five other-class
  co-occurrences; these are not confirmed label errors.
- Completed an AI-assisted provisional stratified review of 48 annotations
  in 47 images: 34 visually acceptable, 14 needing further inspection.
- Nine Day 27 statistical charts generated and reviewed. Original
  training labels, manifests, validation and reserved test splits
  remained unchanged; no inference or retraining was performed.
- Independent human verification, reliable crack detection, full-dataset
  training and independent test evaluation remain pending.

### Day 28 - Targeted Crack Annotation Follow-up

- Day 28 completed a targeted AI-assisted follow-up of 20 crack annotations
  in 20 distinct training images: 14 priority and six comparison cases
  (selection seed 28). The completed review export passed validation.
- Seven cases were accepted provisionally and 13 were retained for
  further inspection (7 class-only, 2 box-only, 1 both and 3 unclear).
- Binary accept/further-review agreement with the paired Day 27 decisions
  was 17/20 (85%); harmonized five-category agreement was 16/20 (80%).
  V009, V015, V018 and V019 changed mapped decisions.
- Source training label digest and Day 20/24 subset manifests matched;
  nine local analysis reports and eight charts were generated and reviewed.
- No new labels, training subset, checkpoint, inference results or
  evaluation metrics were produced. Independent expert review, verified
  corrections, reliable crack detection, full training and independent
  test evaluation remain pending.

### Day 29 - Crack-Focused Training Subset

- Day 29 created a verified crack-focused 563-image training manifest
  by seeded one-for-one swaps starting from Day 24; 36 of 200000
  proposals were accepted (seed 29), with objective 1.729889 to
  0.000006. All four crack geometry targets were reached.
- Crack annotations increased from 130 to 228 (+75.38%); original
  crack annotation coverage rose from 19.97% to 35.02%.
  Crack-containing images increased from 86 to 114, and small or
  thin crack labels from 54 to 103 (+90.74%).
- The five noncrack raw class counts were unchanged. Day 29 retains
  527 of Day 24's 563 images (93.61%), replacing 36; total raw labels
  increased from 1242 to 1340. The original dataset is unchanged.
- Original training label hash and earlier subset manifests verified.
  Ten local output files (six CSVs, one JSON, two image lists and
  one dataset YAML) and eight charts were generated and reviewed.
- Day 29 itself produced no new checkpoint or inference metrics;
  its verified training input was used for Day 30.

### Day 30 - Crack-Focused Training and Controlled Validation

- Day 30 completed fresh six-epoch YOLO11n CPU training on the
  verified Day 29 crack-focused manifest (563 images, 1340 labels),
  then evaluated the Day 20, Day 25 and Day 30 best checkpoints
  at both 320px and 480px on the original 810-image validation split.
- The best crack AP50-95 was Day 30 / 320px (2.3005%); the best
  weak-class mean AP50-95 was Day 30 / 480px (6.4912%).
  Day 30 / 480px also had the highest recall (49.76%) and mAP50
  (45.59%) among these six evaluations.
- Day 20 / 480px still leads overall mAP50-95 (34.0500% versus
  Day 30's 33.7150%). At the same 480px resolution Day 30 improved
  crack AP over Day 25 by 1.6074 percentage points, but precision
  fell by 16.1740 points. Day 30 remains experimental.
- All 116 historical reproducibility checks passed within 0.02 pp
  (maximum reported difference 0.000000 pp). Six validation runs,
  four CSVs, one JSON evaluation record and eight charts completed.
  Original labels, source manifests and historical checkpoints were
  preserved; no reserved-test evaluation or independent annotation
  correction was performed.

### Day 31 - Controlled Crack-Focused Confidence Diagnostics

- Day 31 reused the three existing best checkpoints (Day 20 sorted,
  Day 25 class-aware and Day 30 crack-focused) at 320px and 480px
  on the original 810 validation images and 1,744 annotations.
  Six cases, 4,860 single-image inference calls, 12 confidence
  thresholds, and five detailed GT thresholds were completed.
- All 1,680 Day 26 historical count checks matched exactly.
  The Day 30 evaluation reports and all three checkpoint identities,
  original validation paths and label hashes passed verification.
- Day 30 / 480px achieved the highest tested pooled F1 (35.20%
  at confidence 0.25) and crack F1 (15.19% at confidence 0.10).
  Day 20 / 480px remains the overall mAP50-95 leader (34.0500%).
- At 480px and confidence 0.25, Day 30 produced 493 TP, 564 FP
  and 1,251 FN; precision 46.64%, recall 28.27%, weak recall 16.50%.
  Seven of 177 cracks matched, compared with zero for both baselines.
- At 480px and confidence 0.10, Day 30 matched 24/177 cracks
  (13.56% recall), with 115 crack false positives. At 0.01 it
  matched 72/177 but produced 2,632 crack false positives.
- Small and thin cracks remain particularly difficult: Day 30 / 480px
  at 0.10 matched only 3/52 small-and-thin, 2/23 small-only,
  0/3 thin-only and 19/99 neither. All three models missed 151/177
  cracks at this setting; 21 matched only Day 30.
- Fourteen CSV reports, one JSON settings record, diagnostic example
  outputs and fifteen charts were generated. The reserved test split,
  original dataset labels and checkpoint weights were unchanged.
  No new training or independent test evaluation occurred.

### Day 32 - Class-Specific Confidence Policy Optimization

- Day 32 planned five confidence policies (fixed 0.25, best global
  pooled F1, crack override, classwise F1 and exact pooled F1) for
  the Day 20, Day 25 and Day 30 checkpoints at 320px and 480px.
  The original validation set was unchanged (810 images, 1,744 labels).
- The finite grid contains 2,985,984 possible threshold vectors per
  model/resolution. All six exact pooled-F1 certificates ended with
  zero integer residual; no brute-force enumeration was required.
- Direct verification completed 4,860 fresh image inference calls
  and 23,490 rematches across 30 logical policy cases (29 distinct
  model/resolution/policy vectors). All 1,050 planned count checks
  and all 84 historical Day 31 global error-count checks matched
  exactly (1,134/1,134; zero differences).
- Day 30 / 480px best-global pooled F1 was 35.20%, macro F1 43.13%
  and crack F1 6.83%. Exact pooled-optimal F1 reached 36.09%
  (+0.89 pp; 525 TP, 640 FP, 1,219 FN). Its macro F1 was 47.56%
  and crack F1 13.60%. Classwise F1 led macro F1 (48.63%);
  crack override and classwise F1 tied for best crack F1 (15.19%).
- At Day 30 / 480px, the pooled-optimal policy detected 17/177 cracks
  with 56 FP; the crack-focused policies detected 24/177 with
  115 FP. Maximizing F1 does not solve weak crack detection.
  Day 30 / 320px pooled-optimal crack F1 fell relative to its best
  global cutoff (9.27% to 3.33%). No new AP or mAP was measured.
- Planning produced four CSVs and JSON; full direct verification
  produced ten CSVs and JSON. Both visualization runs passed,
  generating all fifteen expected PNG charts. These results are
  validation-only; dataset splits, original labels, historical
  weights and running application thresholds remain unchanged.
  Full training and independent reserved-test evaluation remain pending.

### Day 33 - Weak-Class Localization Audit

- Day 33 completed a report-only weak-class localization and persistent
  failure audit of the Day 32 full direct-verification reports. Three
  existing checkpoints, two resolutions and five policies yielded
  30 cases and 52,320 GT events for 1,744 unique validation annotations.
  All six optimizer certificates and all 1,134 Day 32 count checks
  (1,050 planned + 84 historical global) were verified again.
- Day 30 / 480px classwise-F1 matched 363/1,406 weak-class annotations,
  versus 232/1,406 for best-global F1. All 232 original correct
  matches were retained, and 131 additional weak objects matched.
  Of these 131, 96 were previously unpaired GT, 11 classification
  errors, 19 localization errors and five combined errors.
- Across all five policies for Day 30 / 480px, 1,043/1,406 weak
  annotations (74.18%) never correctly matched; 732/1,406 (52.06%)
  were unpaired missed GT in every policy. The latter is a subset
  of the former. Crack: 153/177 (86.44%) never matched; 120/177
  remained missed GT in every policy.
- Under classwise F1, small-or-thin weak-class recall was 5/142
  (3.52%), versus 358/1,264 (28.32%) for neither-small-nor-thin
  annotations. None of 26 small-or-thin dents or 38 small-or-thin
  scratches matched under any of these five policies. Geometry is
  nominal 480px projection, not physical damage dimensions.
- Day 33 generated eight CSVs (13,926 data rows), one JSON settings
  record and twelve charts. Visualization reverified all eight
  report SHA256 hashes and every reconstructed CSV row. No model
  inference, training, threshold re-optimization, label or weight
  changes, new AP/mAP measurements or reserved-test evaluation.

### Day 34 - Controlled Higher-Resolution Inference

- Day 34 completed a controlled 480px versus 640px inference
  comparison of the three existing checkpoints with the five Day 32
  480px confidence policies locked per checkpoint. Original validation:
  810 images and 1,744 unique annotations; 30 logical policy cases
  (28 distinct checkpoint/resolution/vector cases); 4,860 fresh
  prediction calls and 22,680 distinct rematches.
- Before 640px evaluation, every historical 480px count check
  (630/630) and per-annotation/policy diagnostic event check
  (26,160/26,160) matched the Day 32 baseline. The Day 33 source
  audit and persistent-failure identities were also reverified.
- All 15 logical comparisons lost pooled and macro F1 at 640px,
  and all 15 gained false positives; 12/15 lost true positives.
  Day 30 / pooled optimal declined from 36.09% to 31.54% pooled F1
  (-4.55 pp), with TP 525 to 496, FP 640 to 905 and FN 1,219 to
  1,248. The 480px configuration remains the leading tested
  pooled-F1 candidate; no 640px policy reoptimization was performed.
- Day 30 weak-class any-policy never-matched counts changed from
  1,043/1,406 (74.18%) to 1,028/1,406 (73.12%): 97 annotations
  recovered and 82 lost, a retrospective net gain of 15 distinct
  weak annotations, not ensemble or single-policy performance.
  Crack never-matched counts increased from 153/177 to 156/177.
- Day 30 CPU mean prediction wall time (first call excluded)
  increased from 125.89 to 150.14 ms and median from 113.75 to
  144.56 ms. These are sequential predict-call wall times, not
  isolated neural-network inference timings.
- Full evaluation saved 18 CSVs (67,734 data rows, including
  52,320 repeated GT-event records for the same 1,744 annotations)
  and one experiment settings JSON. Visualization verified all
  18 CSV hashes, reconstructed 11 derived reports and two
  baseline-check reports, checked direct counts/metrics and
  generated all 14 PNG charts. No new training, label/split,
  weight or confidence-vector changes, AP/mAP measurement or
  reserved-test evaluation.

## Annotation Visualization Results (Day 8)

| Dataset Split | Sample Images |
|---------------|---------------|
| Training | 5 |
| Validation | 3 |
| Testing | 5 |
| Total | 13 |

## Pretrained AI Model Information (Day 9)

| Parameter | Value |
|-----------|-------|
| Model | YOLO11n |
| Task | Object detection |
| Layers | 181 |
| Parameters | 2624080 |
| Computational complexity | 6.7 GFLOPs |
| Pretrained classes | 80 |
| PyTorch | 2.16.0+cpu |
| TorchVision | 0.29.2+cpu |
| Ultralytics | 8.4.251 |
| Processing device | CPU |
| CUDA available | No |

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

At the end of Day 9, custom training was still pending.
The first custom damage model was trained on Day 10.

## Experimental Training Results (Days 10-12)

All experimental runs used YOLO11n, CPU training,
a 320-pixel input size, batch size 2 and seed 42.

| Training Parameter | Day 10 | Day 11 | Day 12 |
|--------------------|--------|--------|--------|
| Experiment | Smoke test | CPU pilot | Class-aware |
| Training images | 64 | Approx. 282 (10%) | 282 |
| Validation images | 16 | 810 | 810 |
| Epochs | 1 | 3 | 3 |
| Training pipeline time | 34.53 s | 560.34 s | 543.59 s |

### Day 10 Smoke-Test Validation

| Metric | Result |
|--------|--------|
| Validation annotations | 32 |
| Precision | 3.52% |
| Recall | 49.7% |
| mAP50 | 1.38% |
| mAP50-95 | 0.718% |
| Validation inference time | 48.1 ms/image |

These are the final checkpoint validation metrics
from the 16-image smoke-test validation subset.
They are not directly comparable with scores on
the full validation split.

### Day 11 CPU Pilot Epoch Results

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| 1 | 36.47% | 12.97% | 14.54% | 10.23% |
| 2 | 63.87% | 20.99% | 26.10% | 20.69% |
| 3 | 65.19% | 23.53% | 28.23% | 22.90% |

### Day 12 Class-Aware Epoch Results

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| 1 | 30.86% | 19.43% | 13.08% | 9.08% |
| 2 | 65.71% | 23.64% | 25.69% | 19.92% |
| 3 | 45.70% | 24.86% | 26.95% | 20.47% |

### Controlled Checkpoint Comparison

All three checkpoints were evaluated on the same
810 validation images at 320 pixels with common
evaluation settings.

| Metric | Day 10 | Day 11 | Day 12 |
|--------|--------|--------|--------|
| Precision | 0.67% | 65.13% | 45.62% |
| Recall | 13.28% | 23.40% | 24.86% |
| mAP50 | 0.87% | 28.16% | 26.89% |
| mAP50-95 | 0.35% | 22.86% | 20.40% |

The Day 11 checkpoint achieved the highest overall
validation mAP50-95. Day 12 produced a higher recall,
but lower overall mAP.

These values are object detection evaluation metrics,
not overall classification accuracy.

### Per-Class AP50-95

| Damage Category | Day 11 | Day 12 |
|-----------------|--------|--------|
| Dent | 0.8824% | 0.9245% |
| Scratch | 0.6727% | 0.4623% |
| Crack | 0.0070% | 0.2060% |
| Glass shatter | 66.7758% | 50.2231% |
| Lamp broken | 15.7403% | 14.7333% |
| Tire flat | 53.0987% | 55.8322% |

The class-aware sampling experiment shows that
improving image-level class representation does
not necessarily improve every damage category.

## Day 13 - Bounding Box Size Analysis Results

| Split | Images | Annotations |
|-------|--------|-------------|
| Training | 2816 | 6211 |
| Validation | 810 | 1744 |
| Total | 3626 | 7955 |

### Diagnostic Criteria

- Small bounding box: projected area below 1024 square pixels.
- Thin bounding box: shorter projected side below 16 pixels.
- Resolutions analyzed: 320, 480 and 640 pixels.

Projected dimensions were estimated using
aspect-ratio-preserving resize scaling. These
project-specific thresholds are not damage severity
categories or official COCO evaluation definitions.

### Crack Annotation Analysis

| Split | Resolution | Crack Annotations | Small Boxes | Thin Boxes |
|-------|------------|-------------------|-------------|------------|
| Training | 320 | 651 | 60.37% | 41.94% |
| Training | 480 | 651 | 39.78% | 28.26% |
| Training | 640 | 651 | 25.50% | 18.13% |
| Validation | 320 | 177 | 55.37% | 46.89% |
| Validation | 480 | 177 | 42.37% | 31.07% |
| Validation | 640 | 177 | 30.51% | 18.64% |

Cracks are frequently represented by small or thin
bounding boxes. Increasing resolution reduces the
proportion of boxes below the diagnostic thresholds.

This identifies small damage size as a possible
contributor to weak detection. Other factors may
include training duration, sample representation,
visual complexity and annotation quality.

### Generated Statistical Charts

- bounding_box_resolution_comparison.png
- bounding_box_class_comparison.png
- bounding_box_area_distribution.png

The charts compare small and thin bounding boxes
across resolutions and categories, and display the
distribution of relative bounding box areas.

## Day 13 - Input Resolution Evaluation Results

### Controlled Evaluation Setup

| Parameter | Value |
|-----------|-------|
| Model | YOLO11n |
| Checkpoint | Day 11 CPU pilot best.pt |
| Original training input size | 320 |
| Validation images | 810 |
| Validation annotations | 1744 |
| Processing device | CPU |
| Evaluated input sizes | 320, 480, 640 |
| Additional model training | No |

The same checkpoint and validation split were used.
The requested inference input size was the intended
changed parameter. Actual input tensor dimensions may
also depend on image aspect ratio and padding.

### Overall Performance

| Resolution | Precision | Recall | mAP50 | mAP50-95 |
|------------|-----------|--------|-------|----------|
| 320 | 65.13% | 23.40% | 28.16% | 22.86% |
| 480 | 82.66% | 25.10% | 27.83% | 21.24% |
| 640 | 78.54% | 23.31% | 20.70% | 13.54% |

### Inference Speed

| Resolution | Inference (ms/image) | Evaluation Time (s) |
|------------|----------------------|---------------------|
| 320 | 42.94 | 70.50 |
| 480 | 74.62 | 97.54 |
| 640 | 118.61 | 146.27 |

Reported inference time measures model forward-pass
time. Total evaluation time includes the complete
validation run and additional processing.

### Per-Class AP50-95

| Category | 320 | 480 | 640 |
|----------|-----|-----|-----|
| Dent | 0.8824% | 0.6003% | 0.2671% |
| Scratch | 0.6727% | 0.3047% | 0.2004% |
| Crack | 0.0070% | 0.0042% | 0.0067% |
| Glass shatter | 66.7758% | 57.0971% | 32.5785% |
| Lamp broken | 15.7403% | 14.2810% | 9.7931% |
| Tire flat | 53.0987% | 55.1474% | 38.4151% |

### Main Findings

- 320 pixels achieved the best overall mAP50-95
  and lowest measured inference time.
- 480 pixels achieved the highest precision and recall,
  and improved tire flat AP50-95.
- 640 pixels required approximately 2.76 times the
  inference time of 320 pixels, with lower overall mAP.
- Increasing inference resolution did not resolve
  weak crack, scratch and dent detection.
- Training specifically at higher resolution has not
  yet been evaluated.

The current checkpoint was trained at 320 pixels with
limited data and epochs. The results do not establish
that higher-resolution training would be ineffective.

## Day 14 - Detection Error Analysis Results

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


The same Day 11 checkpoint was evaluated at 320 pixels.
A custom greedy diagnostic matcher first pairs same-class
predictions and ground truths with sufficient IoU, then
classifies remaining pairs and unpaired boxes into error
events. Each box can be assigned to at most one event.

These fixed-threshold results are separate from official
YOLO validation metrics and mAP.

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


### Detection Error Distribution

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


### Key Findings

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


### Diagnostic Outputs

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


The selected experimental checkpoint remains the Day 11
CPU pilot model. No new checkpoint was created on Day 14.

## Day 15 - Confidence Threshold Evaluation Results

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

### Overall Results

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

### Per-Class Recall

| Damage category | Ground truths | 0.01 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.35 | 0.50 |
|-----------------|---------------|------|------|------|------|------|------|------|------|
| Dent | 501 | 40.72% | 10.78% | 3.99% | 1.60% | 0.60% | 0.20% | 0.20% | 0.20% |
| Scratch | 728 | 20.88% | 2.61% | 0.41% | 0.14% | 0.14% | 0.14% | 0.14% | 0.14% |
| Crack | 177 | 1.13% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Glass shatter | 135 | 98.52% | 95.56% | 94.81% | 93.33% | 92.59% | 92.59% | 91.11% | 90.37% |
| Lamp broken | 141 | 67.38% | 43.26% | 28.37% | 22.70% | 18.44% | 14.89% | 12.06% | 8.51% |
| Tire flat | 62 | 87.10% | 80.65% | 79.03% | 77.42% | 77.42% | 75.81% | 74.19% | 72.58% |

### Findings and Limitations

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

### Generated Reports and Charts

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

## Day 16 - Higher-Resolution Training and Controlled Evaluation

### Objectives

- Investigate whether training at 480 pixels improves detection.
- Separate training image size from evaluation image size.
- Measure the effect on weak damage classes and CPU runtime.
- Preserve the original data and all previous model checkpoints.

### Completed Tasks

- Added cpu_pilot_480 to configs/training.yaml without removing
  the CPU pilot, class-aware or GPU training profiles.
- Validated the configuration and completed three CPU training epochs.
- Compared the saved args.yaml files; only imgsz, name and
  save_dir differed between Day 11 and Day 16.
- Verified the new best.pt and last.pt files.
- Implemented compare_training_resolutions.py and evaluated both
  checkpoints at both 320 and 480 pixels.
- Confirmed 810 validation images, 1744 annotations and six classes.
- Generated four overall results, 24 per-class rows and 22
  training-effect rows.
- Generated all five statistical charts with
  visualize_training_resolutions.py.

### Training Configuration

| Parameter | Day 11 | Day 16 |
|-----------|--------|--------|
| Training profile | cpu_pilot | cpu_pilot_480 |
| Starting model | yolo11n.pt | yolo11n.pt |
| Training fraction | 0.10 | 0.10 |
| Validation split | Original 810 images | Original 810 images |
| Epochs | 3 | 3 |
| Image size | 320 | 480 |
| Batch size | 2 | 2 |
| Device | CPU | CPU |
| Seed | 42 | 42 |
| Workers | 0 | 0 |
| AMP | False | False |
| Mosaic | 0.0 | 0.0 |
| Patience | 5 | 5 |
| Training pipeline time | 560.34 s | 1059.30 s |

Both experiments started from the original pretrained
YOLO11n file, not from a resumed Day 11 checkpoint.
Higher-resolution training took about 17 minutes 39 seconds
on CPU, compared with 9 minutes 20 seconds for Day 11.

### Day 16 Epoch-wise Training Results

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| 1 | 48.04% | 17.47% | 18.02% | 14.03% |
| 2 | 69.51% | 23.85% | 28.01% | 21.75% |
| 3 | 91.66% | 23.02% | 30.02% | 23.56% |

These are the training results.csv values. Final checkpoint
validation and separate controlled evaluations can differ
from the per-epoch metrics.

Training output:

```text
data/processed/training/cpu_pilot_480/
    weights/
        best.pt
        last.pt
    args.yaml
    results.csv
```

### Controlled 2 x 2 Checkpoint Evaluation

| Setting | Value |
|---------|-------|
| Split | val |
| Validation images | 810 |
| Ground truth annotations | 1744 |
| Device / batch / workers | CPU / 2 / 0 |
| Evaluation image sizes | 320, 480 |
| Confidence filter | 0.001 |
| NMS IoU | 0.70 |
| Maximum detections | 300 |
| Rectangular validation | True |
| Test-time augmentation | False |
| Evaluation plots / JSON export | False / False |
| Total comparison time | 347.12 seconds |

Each trained checkpoint was evaluated under the same
validation settings at both sizes. The comparison verifies
class IDs and counts, original dataset paths, saved training
arguments and checkpoint paths; it records checkpoint
SHA-256 hashes and software versions in the experiment JSON.
The NMS IoU setting is distinct from the IoU thresholds
used to calculate AP and mAP.

### Overall Comparison

| Checkpoint | Train (px) | Eval (px) | Precision | Recall | mAP50 | mAP50-95 | Weak mean AP50-95 | Inference (ms/image) |
|------------|------------|-----------|-----------|--------|-------|----------|-------------------|----------------------|
| Day 11 | 320 | 320 | 65.13% | 23.40% | 28.16% | 22.86% | 0.5207% | 47.25 |
| Day 11 | 320 | 480 | 82.66% | 25.10% | 27.83% | 21.24% | 0.3031% | 79.94 |
| Day 16 | 480 | 320 | 66.19% | 24.70% | 29.54% | 23.34% | 1.0561% | 45.80 |
| Day 16 | 480 | 480 | 91.30% | 23.70% | 29.83% | 23.55% | 0.6948% | 77.27 |

The inference column is the model forward-pass time
reported by Ultralytics during this controlled comparison.

### Per-Class AP50-95

Column labels indicate checkpoint day / evaluation size.

| Category | D11 / 320 | D11 / 480 | D16 / 320 | D16 / 480 |
|----------|-----------|-----------|-----------|-----------|
| Dent | 0.882418% | 0.600269% | 2.343062% | 1.483206% |
| Scratch | 0.672707% | 0.304728% | 0.775180% | 0.580226% |
| Crack | 0.006960% | 0.004228% | 0.050050% | 0.021012% |
| Glass shatter | 66.775804% | 57.097116% | 66.418036% | 61.874213% |
| Lamp broken | 15.740277% | 14.281016% | 13.215916% | 17.286699% |
| Tire flat | 53.098661% | 55.147405% | 57.216308% | 60.065320% |

### Effects of Higher-Resolution Training

Day 16 minus Day 11 at the same evaluation resolution;
all entries are percentage-point changes.

| Category / metric | At 320px eval (pp) | At 480px eval (pp) |
|-------------------|--------------------|--------------------|
| Dent AP50-95 | +1.4606 | +0.8829 |
| Scratch AP50-95 | +0.1025 | +0.2755 |
| Crack AP50-95 | +0.0431 | +0.0168 |
| Glass shatter AP50-95 | -0.3578 | +4.7771 |
| Lamp broken AP50-95 | -2.5244 | +3.0057 |
| Tire flat AP50-95 | +4.1176 | +4.9179 |
| Weak-class mean AP50-95 | +0.5354 | +0.3917 |
| Overall mAP50-95 | +0.4736 | +2.3127 |

### Findings and Model Selection

The higher-resolution-trained Day 16 checkpoint achieved
higher overall mAP50-95 when both checkpoints were evaluated
at the same input size: +0.4736 percentage points (pp) at
320px and +2.3127 pp at 480px.

At 320px, dent, scratch, crack and tire flat AP50-95
improved, but glass shatter and lamp broken declined.
At 480px, all six class AP50-95 scores improved relative
to Day 11 evaluated at 480px.

Weak-class mean AP50-95 is the unweighted mean of dent,
scratch and crack AP50-95. At 320px it increased from
0.5207% to 1.0561% (+0.5354 pp, approximately +102.8%
relative to the low baseline). Absolute AP remains low;
crack detection is particularly unreliable.

The best overall tested configuration was Day 16 at 480px
(23.55% validation mAP50-95). The same checkpoint at 320px
had the highest weak-class mean AP50-95 and the lowest
measured CPU forward-pass time. The highest recall among
these four configurations was Day 11 at 480px (25.10%).

Precision and recall are Ultralytics validation metrics,
not overall accuracy or Day 14-15 pooled fixed-threshold
precision and recall. Inference times exclude pre- and
postprocessing; differences at the same evaluation size
may reflect runtime variability and are not proof of an
intrinsic architecture speedup.

Only one training run per resolution was compared. The
recorded settings match except image size and output naming,
but the experiment does not establish across-seed robustness.
The 374-image independent test split remains untouched.


### Generated Evaluation Reports and Charts

```text
data/processed/evaluation/day16_training_resolution/
    checkpoint_resolution_comparison.csv
    checkpoint_per_class_comparison.csv
    training_resolution_effect.csv
    experiment_settings.json
    validation_runs/
    charts/
        overall_metric_comparison.png
        per_class_ap_comparison.png
        weak_class_ap_comparison.png
        training_resolution_effect.png
        inference_time_comparison.png
```

The visualization script reads and validates the existing
reports, checks metric consistency and generates charts
without running training or inference.

### Reproduction Commands

```powershell
python scripts/train_model.py --profile cpu_pilot_480 --dry-run
python scripts/train_model.py --profile cpu_pilot_480
python scripts/compare_training_resolutions.py --dry-run
python scripts/compare_training_resolutions.py
python scripts/visualize_training_resolutions.py
```

The comparison dry run verifies the dataset, both
checkpoints and their saved training arguments.
The comparison itself performs four validation runs,
not additional training. Repeated training/evaluation runs
use new output directories; preserve the original experiment
folders. The comparison expects the original named checkpoint
folders. To plot a repeated comparison, specify its actual
run directory with --run-dir.

## Day 17 - Increased Training Dataset Coverage and Controlled Evaluation

### Objective

Investigate whether increasing training coverage from 10%
to 20% improves detection when the training resolution,
initial model, epoch count, seed and other saved training
settings remain fixed.

### Completed Tasks

- Added cpu_pilot_480_20pct to configs/training.yaml while preserving all earlier profiles.
- Verified the configuration with a dry run.
- Trained YOLO11n from the original pretrained weights using a 20% training fraction.
- Completed three CPU epochs and verified best.pt and last.pt.
- Compared saved args.yaml files; only fraction, name and save_dir differed.
- Implemented compare_training_coverage.py and performed four controlled validation runs.
- Verified the original 810 validation images and 1744 annotations.
- Generated four overall rows, 24 per-class rows and 22 effect rows.
- Implemented visualize_training_coverage.py; generated and reviewed five charts.
- Preserved all prior checkpoints and the independent test split.

### Training Configuration

| Parameter | Day 16 | Day 17 |
|-----------|--------|--------|
| Training profile | cpu_pilot_480 | cpu_pilot_480_20pct |
| Starting weights | yolo11n.pt | yolo11n.pt |
| Original training images | 2816 | 2816 |
| Training fraction | 0.10 | 0.20 |
| Approximate training images | 282 | 563 |
| Validation images | 810 | 810 |
| Epochs | 3 | 3 |
| Image size | 480 | 480 |
| Batch size | 2 | 2 |
| Device | CPU | CPU |
| Workers | 0 | 0 |
| Seed | 42 | 42 |
| AMP | False | False |
| Mosaic | 0.0 | 0.0 |
| Patience | 5 | 5 |
| Training pipeline time | 1059.30 s | 1348.66 s |

Training image counts are approximate fractions of 2816,
not separately verified class-aware subsets. Both profiles
use the original data/datasets/yolo/data.yaml configuration.
The Day 17 training pipeline completed in 22 minutes
28.66 seconds. Both checkpoints remain available.

### Day 17 Epoch-wise Training Results

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| 1 | 70.80% | 26.19% | 32.50% | 25.28% |
| 2 | 44.94% | 30.68% | 33.02% | 24.87% |
| 3 | 55.29% | 36.39% | 36.86% | 29.47% |

These are the per-epoch results.csv metrics. The separate
controlled validation results below use best.pt and the
common evaluation settings; they are not identical to
the last training epoch metrics.

Training output:

```text
data/processed/training/cpu_pilot_480_20pct/
    weights/
        best.pt
        last.pt
    args.yaml
    results.csv
```

### Controlled Evaluation Settings

| Setting | Value |
|---------|-------|
| Split | val |
| Validation images | 810 |
| Ground truth annotations | 1744 |
| Device / batch / workers | CPU / 2 / 0 |
| Evaluation image sizes | 320, 480 |
| Confidence filter | 0.001 |
| NMS IoU | 0.70 |
| Maximum detections | 300 |
| Rectangular validation | True |
| Test-time augmentation | False |
| Evaluation plots / JSON export | False / False |

The comparison verifies dataset paths, six class IDs,
validation image-label matching and annotation counts,
saved training parameters and checkpoint paths; it records
SHA-256 checkpoint hashes and software versions in its JSON.
Precision and recall are Ultralytics validation metrics,
not fixed-confidence pooled metrics or overall accuracy.
The NMS IoU is distinct from the IoU thresholds used for AP.

### Overall Controlled Comparison

| Checkpoint | Training coverage | Eval (px) | Precision | Recall | mAP50 | mAP50-95 | Weak mean AP50-95 | Inference (ms/image) |
|------------|-------------------|-----------|-----------|--------|-------|----------|-------------------|----------------------|
| Day 16 | 10% | 320 | 66.19% | 24.70% | 29.54% | 23.34% | 1.0561% | 42.47 |
| Day 16 | 10% | 480 | 91.30% | 23.70% | 29.83% | 23.55% | 0.6948% | 88.66 |
| Day 17 | 20% | 320 | 50.55% | 36.12% | 35.30% | 27.96% | 1.7755% | 42.96 |
| Day 17 | 20% | 480 | 70.16% | 34.87% | 36.95% | 29.59% | 1.6759% | 71.12 |

Both checkpoints were trained at 480px. The table uses
the Day 17 controlled validation runs; the repeated Day 16
detection metrics reproduce the Day 16 comparison, but
inference timings vary across runs. Inference is the CPU
forward-pass time per image, excluding pre/postprocessing.
It does not establish a hardware-independent speed gain.

### Per-Class AP50-95 Comparison

| Category | D16 / 320 | D16 / 480 | D17 / 320 | D17 / 480 |
|----------|-----------|-----------|-----------|-----------|
| Dent | 2.343062% | 1.483206% | 1.877874% | 1.799467% |
| Scratch | 0.775180% | 0.580226% | 3.179428% | 3.132359% |
| Crack | 0.050050% | 0.021012% | 0.269200% | 0.095774% |
| Glass shatter | 66.418036% | 61.874213% | 69.665549% | 71.968388% |
| Lamp broken | 13.215916% | 17.286699% | 23.834327% | 27.499744% |
| Tire flat | 57.216308% | 60.065320% | 68.950932% | 73.068072% |

Values are AP50-95 percentages, not per-class accuracy.
Column labels show checkpoint day / evaluation resolution.

### Effect of Increased Training Coverage

| Category / metric | At 320px eval (pp) | At 480px eval (pp) |
|-------------------|--------------------|--------------------|
| Precision | -15.6335 | -21.1461 |
| Recall | +11.4159 | +11.1754 |
| mAP50 | +5.7641 | +7.1206 |
| mAP50-95 | +4.6265 | +6.0422 |
| Dent AP50-95 | -0.4652 | +0.3163 |
| Scratch AP50-95 | +2.4042 | +2.5521 |
| Crack AP50-95 | +0.2192 | +0.0748 |
| Glass shatter AP50-95 | +3.2475 | +10.0942 |
| Lamp broken AP50-95 | +10.6184 | +10.2130 |
| Tire flat AP50-95 | +11.7346 | +13.0028 |
| Weak-class mean AP50-95 | +0.7194 | +0.9811 |

Changes are Day 17 minus Day 16 at the same evaluation
resolution, calculated from unrounded values; pp denotes
percentage points.

### Findings and Model Selection

At 480px evaluation, validation mAP50-95 increased from
23.551779% to 29.593967% (+6.042188 pp, approximately
+25.65% relative). All six class AP50-95 values improved
at this size. Recall increased from 23.70% to 34.87%,
while precision decreased from 91.30% to 70.16%.
At 320px, recall reached 36.12%, mAP50-95 was 27.96%,
and weak-class mean AP50-95 reached 1.7755%; dent AP
declined relative to Day 16 at this size.

At the end of Day 17, the checkpoint at 480px was the best
overall experimental configuration by validation mAP50-95.
The same checkpoint at 320px has the highest recall
and weak-class mean AP among the four Day 17 comparisons.
The Day 16 checkpoint at 320px was marginally fastest
in the Day 17 runs (42.47 ms/image versus 42.96 for Day 17).
These timings reflect observed CPU performance, not a
guaranteed speedup from increased training coverage.

Weak-class mean AP50-95 is the unweighted mean for
dent, scratch and crack. Although it increased, absolute
weak-class AP remains very low and crack detection
is still unreliable. The larger fraction increases the
number of training images and, with fixed epochs,
the number of training updates. The experiment does not
isolate sample diversity from optimizer updates or establish
across-seed robustness; only one run per fraction was tested.
The 374-image independent test split remains reserved.

### Generated Evaluation Reports and Charts

```text
data/processed/evaluation/day17_training_coverage/
    checkpoint_coverage_comparison.csv
    checkpoint_per_class_comparison.csv
    training_coverage_effect.csv
    experiment_settings.json
    validation_runs/
    charts/
        overall_metric_comparison.png
        per_class_ap_comparison.png
        weak_class_ap_comparison.png
        training_coverage_effect.png
        inference_time_comparison.png
```

The visualizer validates the four overall results,
24 class-level records, 22 effects and experiment metadata
before generating the five charts. It performs no inference
or training.

### Reproduction Commands

```powershell
python scripts/train_model.py --profile cpu_pilot_480_20pct --dry-run
python scripts/train_model.py --profile cpu_pilot_480_20pct
python scripts/compare_training_coverage.py --dry-run
python scripts/compare_training_coverage.py
python scripts/visualize_training_coverage.py
```

Preserve the original named training runs. The comparison
expects the original Day 16 and Day 17 checkpoint folders.
Repeated evaluation runs use timestamped directories; pass
the actual directory to the visualizer using --run-dir.
No test-set evaluation is performed by these scripts.

---

## Day 18 - Extended Training Duration and Learning Curve Analysis

### Objective

Evaluate whether a longer planned training run improves
vehicle damage detection using the same original dataset
fraction, initial pretrained weights, training resolution,
seed and other saved training arguments.

### Completed Tasks

- Added cpu_pilot_480_20pct_6epochs to configs/training.yaml while retaining prior profiles.
- Completed dry-run configuration verification and six CPU training epochs.
- Verified that best.pt and last.pt exist.
- Compared saved args.yaml files; only epochs, name and save_dir differed.
- Implemented compare_training_duration.py and evaluated the Day 17 and Day 18 best checkpoints at 320px and 480px.
- Verified 810 validation images, 1744 annotations and all six classes.
- Generated four overall, 24 per-class and 22 duration-effect records.
- Implemented visualize_training_duration.py and generated and reviewed seven charts.
- Analyzed epoch-wise metrics and training/validation losses.
- Selected Day 18 at 480px by validation mAP50-95.
- Preserved prior checkpoints and the independent test split.

### Training Configuration

| Parameter | Day 17 | Day 18 |
|-----------|--------|--------|
| Training profile | cpu_pilot_480_20pct | cpu_pilot_480_20pct_6epochs |
| Starting weights | yolo11n.pt | yolo11n.pt |
| Training fraction | 0.20 | 0.20 |
| Approximate training images | 563 | 563 |
| Validation images | 810 | 810 |
| Planned / completed epochs | 3 / 3 | 6 / 6 |
| Image size | 480 | 480 |
| Batch size | 2 | 2 |
| Device | CPU | CPU |
| Workers | 0 | 0 |
| Seed | 42 | 42 |
| AMP | False | False |
| Mosaic | 0.0 | 0.0 |
| Patience | 5 | 5 |
| Training pipeline time | 1348.66 s | 2531.02 s |

The image count is an approximation from 20% of the
2816 original training images, not a verified count of the
actual selected subset. Both runs use the original dataset
configuration at data/datasets/yolo/data.yaml. Day 18 started
from the original pretrained weights, not a resumed Day 17
checkpoint. The training pipeline took 42 minutes 11.02 seconds.

Training artifacts:

```text
data/processed/training/cpu_pilot_480_20pct_6epochs/
    weights/
        best.pt
        last.pt
    args.yaml
    results.csv
```

### Day 18 Epoch-wise Training Results

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| 1 | 58.222% | 30.241% | 28.477% | 21.288% |
| 2 | 51.886% | 33.789% | 33.623% | 24.299% |
| 3 | 50.358% | 39.300% | 36.507% | 27.179% |
| 4 | 74.675% | 32.881% | 37.159% | 27.681% |
| 5 | 67.835% | 37.229% | 38.928% | 29.917% |
| 6 | 65.552% | 40.815% | 42.275% | 33.907% |

These are the per-epoch validation metrics in results.csv.
The separate controlled evaluation below uses best.pt and
a common evaluation configuration. The final training-log
mAP50-95 of 33.907% is not the controlled result of 33.886465%.

### Training and Validation Loss

| Epoch | Train box | Train cls | Train DFL | Val box | Val cls | Val DFL |
|-------|-----------|-----------|-----------|---------|---------|---------|
| 1 | 1.60866 | 4.09881 | 1.73365 | 1.73291 | 3.22758 | 1.82074 |
| 2 | 1.55961 | 2.76631 | 1.65035 | 1.75257 | 2.98553 | 1.70538 |
| 3 | 1.59008 | 2.51075 | 1.65107 | 1.70914 | 2.67414 | 1.73678 |
| 4 | 1.50384 | 2.35518 | 1.64343 | 1.69055 | 2.63223 | 1.76054 |
| 5 | 1.45548 | 2.22592 | 1.58338 | 1.61754 | 2.55616 | 1.65592 |
| 6 | 1.34796 | 2.03078 | 1.48799 | 1.57077 | 2.38603 | 1.63967 |

Training and validation losses generally declined.
Per-epoch mAP50-95 rose throughout the six-epoch run.
Precision and recall fluctuated. There was no clear evidence
of sustained overfitting over the observed six epochs, but
this short run cannot establish its absence or independent
generalization. The two runs have different planned learning-rate
schedules; the first three epochs of Day 18 are not identical
to Day 17, and Day 18 is a fresh run rather than a continuation.

### Controlled Evaluation Settings

| Setting | Value |
|---------|-------|
| Split | val |
| Validation images | 810 |
| Ground truth annotations | 1744 |
| Device / batch / workers | CPU / 2 / 0 |
| Evaluation image sizes | 320, 480 |
| Confidence filter | 0.001 |
| NMS IoU | 0.70 |
| Maximum detections | 300 |
| Rectangular validation | True |
| Test-time augmentation | False |
| Evaluation plots / JSON export | False / False |

The comparison verifies dataset paths, validation image-label
matching and class counts, saved training arguments and checkpoint
paths. It records checkpoint SHA-256 hashes, versions and settings
in experiment_settings.json. NMS IoU is distinct from AP matching IoU.

### Overall Controlled Comparison

| Checkpoint | Epochs | Eval (px) | Precision | Recall | mAP50 | mAP50-95 | Weak mean AP50-95 | Inference (ms/image) |
|------------|--------|-----------|-----------|--------|-------|----------|-------------------|----------------------|
| Day 17 | 3 | 320 | 50.553869% | 36.116592% | 35.302732% | 27.962885% | 1.775501% | 45.05 |
| Day 17 | 3 | 480 | 70.157390% | 34.873013% | 36.946372% | 29.593967% | 1.675867% | 78.08 |
| Day 18 | 6 | 320 | 60.196003% | 41.354939% | 40.626265% | 31.729029% | 4.063980% | 47.86 |
| Day 18 | 6 | 480 | 65.334399% | 40.698523% | 42.227105% | 33.886465% | 4.118506% | 75.85 |

The detection metrics use the common Ultralytics validation
configuration, not the pooled fixed-confidence diagnostics
from Days 14-15. Inference times are CPU forward-pass times,
rounded to two decimals from the Day 18 chart; they exclude
preprocessing and postprocessing. Day 17 detection metrics
were reproduced, while measured CPU timings varied across runs.

### Per-Class AP50-95 Comparison

| Category | D17 / 320 | D17 / 480 | D18 / 320 | D18 / 480 |
|----------|-----------|-----------|-----------|-----------|
| Dent | 1.877874% | 1.799467% | 6.127201% | 4.764304% |
| Scratch | 3.179428% | 3.132359% | 5.775005% | 6.919894% |
| Crack | 0.269200% | 0.095774% | 0.289734% | 0.671320% |
| Glass shatter | 69.665549% | 71.968388% | 74.828878% | 80.459495% |
| Lamp broken | 23.834327% | 27.499744% | 30.713333% | 37.770820% |
| Tire flat | 68.950932% | 73.068072% | 72.640020% | 72.732956% |

Values represent AP50-95, not per-class accuracy. Weak-class
mean AP is the unweighted mean of dent, scratch and crack.

### Effect of Increased Training Duration

| Category / metric | 320px eval (pp) | 480px eval (pp) |
|-------------------|-----------------|-----------------|
| Precision | +9.642134 | -4.822991 |
| Recall | +5.238347 | +5.825510 |
| mAP50 | +5.323533 | +5.280733 |
| mAP50-95 | +3.766144 | +4.292498 |
| Weak-class mean AP50-95 | +2.288479 | +2.442639 |
| Dent AP50-95 | +4.249327 | +2.964837 |
| Scratch AP50-95 | +2.595577 | +3.787535 |
| Crack AP50-95 | +0.020534 | +0.575546 |
| Glass shatter AP50-95 | +5.163329 | +8.491107 |
| Lamp broken AP50-95 | +6.879006 | +10.271076 |
| Tire flat AP50-95 | +3.689088 | -0.335116 |

Changes are Day 18 minus Day 17 at the same evaluation
resolution, in percentage points (pp).

### Findings and Model Selection

At 480px evaluation, mAP50-95 increased from 29.593967%
to 33.886465% (+4.292498 pp, about +14.50% relative).
mAP50 reached 42.227105% and recall reached 40.698523%;
precision decreased by 4.822991 pp to 65.334399%.
Five class AP50-95 scores improved and tire flat decreased
slightly. The weak-class mean AP50-95 increased from 1.675867%
to 4.118506%; absolute weak-class performance remains low.

At 320px evaluation all six class AP50-95 scores improved;
mAP50-95 reached 31.729029%, recall reached 41.354939%
(the highest recall in this comparison) and weak-class
mean AP50-95 reached 4.063980%. The Day 18 checkpoint at
320px had its best dent AP50-95 (6.127201%). At 480px Day 18
had its best scratch and crack AP50-95 (6.919894% and 0.671320%).

The Day 18 checkpoint evaluated at 480px is the new best
overall experimental configuration by validation mAP50-95
and highest weak-class mean AP in the Day 18 comparison.
The Day 17 checkpoint at 320px was fastest in this comparison
(45.05 ms/image); Day 18 at 320px gave 47.86 ms/image and
at 480px gave 75.85 ms/image. Timings vary across runs.

Longer planned training changes optimizer update count and
the learning-rate schedule. Only one run per duration was
compared; no across-seed robustness or independent test result
has been established. The reserved 374-image test split remains
untouched. Fixed-confidence diagnostics for the Day 18 checkpoint
are still pending.

### Generated Evaluation Reports and Charts

```text
data/processed/evaluation/day18_training_duration/
    checkpoint_duration_comparison.csv
    checkpoint_per_class_comparison.csv
    training_duration_effect.csv
    experiment_settings.json
    validation_runs/
    charts/
        overall_metric_comparison.png
        per_class_ap_comparison.png
        weak_class_ap_comparison.png
        training_duration_effect.png
        inference_time_comparison.png
        epoch_metric_comparison.png
        training_validation_loss.png
```

All seven charts were generated and reviewed. The visualization
script validates the saved comparison reports and training logs
before plotting and performs no training or model inference.

### Reproduction Commands

```powershell
python scripts/train_model.py --profile cpu_pilot_480_20pct_6epochs --dry-run
python scripts/train_model.py --profile cpu_pilot_480_20pct_6epochs
python scripts/compare_training_duration.py --dry-run
python scripts/compare_training_duration.py
python scripts/visualize_training_duration.py
```

Preserve the original named Day 17 and Day 18 training runs.
Repeated evaluations produce timestamped output directories;
use --run-dir with the visualizer for a nondefault evaluation
directory. No additional training or inference is performed
by the visualizer.

---

## Day 19 - Controlled Detection Diagnostics and Confidence Optimization

### Objectives and Completed Tasks

- Reused the previous diagnostic matcher and confidence score definitions.
- Implemented compare_detection_diagnostics.py and visualize_detection_diagnostics.py.
- Verified both checkpoints and the original validation class counts.
- Completed a dry run, ten-image smoke test and full 2 x 2 comparison.
- Swept twelve confidence thresholds per case (including four above 0.50).
- Verified historical Day 15 baseline consistency.
- Compared fixed-threshold errors, class recall and candidate operating points.
- Generated and reviewed seven statistical visualization charts.
- Preserved previous training checkpoints and independent test split.

### Evaluation Settings and Method

| Parameter | Value |
|-----------|-------|
| Checkpoints | Day 11 cpu_pilot best.pt; Day 18 cpu_pilot_480_20pct_6epochs best.pt |
| Evaluation resolutions | 320 and 480 pixels for each checkpoint |
| Dataset | Original validation split only |
| Validation images / ground truths per case | 810 / 1744 |
| Processing device | CPU |
| Confidence settings | 0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90 |
| Fixed comparison confidence | 0.25 |
| Correct-match IoU / lower diagnostic IoU | 0.50 / 0.10 |
| NMS IoU / maximum detections per image | 0.70 / 300 |
| Additional training | None |

Four cases use one inference pass per image at confidence 0.01,
or 3240 image inference passes in the full comparison. At each
higher threshold the retained post-NMS predictions are filtered
by confidence and re-matched using the existing Day 14 class-aware,
greedy one-to-one diagnostic matcher. A higher threshold does not
trigger a separate forward pass. All cases use the same 810 images
and original labels; dataset images, weights and older reports
are unchanged.

Pooled precision = TP / (TP + FP); pooled recall = TP / (TP + FN);
pooled F1 = 2TP / (2TP + FP + FN). Pooled weak-class recall uses
the combined 1406 dent, scratch and crack ground truths.
Paired classification/localization errors contribute one FP and
one FN. Unmatched ground truths are a distinct event subset of FN.
The matcher, NMS and maximum-detection cap can affect the counts;
zero denominators are recorded as zero by convention.

The Day 11 at 320px results matched the historical Day 15
baseline at the eight shared confidence thresholds. This verifies
consistency of the saved aggregate detection counts, not independent
test generalization. These fixed-threshold pooled diagnostics are
not official Ultralytics validation precision/recall, AP or mAP.

### Fixed Confidence Comparison (0.25)

| Checkpoint / evaluation | Predictions | TP | FP | FN | Pooled precision | Pooled recall | Pooled F1 | Weak-class recall |
|-------------------------|-------------|----|----|----|------------------|---------------|-----------|-------------------|
| Day 11 / 320px | 684 | 195 | 489 | 1549 | 28.51% | 11.18% | 16.06% | 0.14% |
| Day 11 / 480px | 1266 | 208 | 1058 | 1536 | 16.43% | 11.93% | 13.82% | 0.07% |
| Day 18 / 320px | 826 | 383 | 443 | 1361 | 46.37% | 21.96% | 29.81% | 9.03% |
| Day 18 / 480px | 1061 | 424 | 637 | 1320 | 39.96% | 24.31% | 30.23% | 10.53% |

### Fixed-Confidence Class Recall (0.25)

| Category | Validation annotations | D11 / 320 | D11 / 480 | D18 / 320 | D18 / 480 |
|----------|------------------------|-----------|-----------|-----------|-----------|
| Dent | 501 | 0.20% | 0.20% | 6.39% | 4.79% |
| Scratch | 728 | 0.14% | 0.00% | 13.05% | 17.03% |
| Crack | 177 | 0.00% | 0.00% | 0.00% | 0.00% |
| Glass shatter | 135 | 92.59% | 94.81% | 89.63% | 91.85% |
| Lamp broken | 141 | 14.89% | 17.73% | 59.57% | 69.50% |
| Tire flat | 62 | 75.81% | 87.10% | 82.26% | 87.10% |

### Fixed-Confidence Error Event Distribution (0.25)

| Diagnostic error event | D11 / 320 | D11 / 480 | D18 / 320 | D18 / 480 |
|------------------------|-----------|-----------|-----------|-----------|
| Classification error | 89 | 125 | 43 | 59 |
| Localization error | 11 | 4 | 64 | 88 |
| Classification and localization error | 195 | 249 | 52 | 81 |
| Extra overlapping prediction | 35 | 158 | 56 | 84 |
| Unmatched prediction | 159 | 522 | 228 | 325 |
| Missed ground truth | 1254 | 1158 | 1202 | 1092 |

### Best Tested Pooled-F1 Operating Points

| Checkpoint / evaluation | Confidence maximizing tested F1 | Pooled F1 | Pooled weak-class recall |
|-------------------------|---------------------------------|-----------|--------------------------|
| Day 11 / 320px | 0.50 | 16.62% | 0.14% |
| Day 11 / 480px | 0.65 | 16.20% | 0.00% |
| Day 18 / 320px | 0.20 | 30.42% | 11.66% |
| Day 18 / 480px | 0.20 | 30.28% | 13.16% |

The best threshold is selected among the twelve tested settings
using the maximum pooled F1, breaking exact ties toward the
higher threshold. These settings were selected on validation only.

### Findings and Interpretation

At the common 0.25 confidence and 480px evaluation size, Day 18
versus Day 11 produced 216 more true positives (208 to 424),
421 fewer false positives (1058 to 637) and 216 fewer false
negatives (1536 to 1320). The pooled F1 rose from 13.82% to
30.23%, or about 16.41 percentage points. At 320px, true
positives rose from 195 to 383 and false positives decreased
from 489 to 443; pooled F1 rose from 16.06% to 29.81%.

At fixed confidence 0.25, Day 18 at 320px has higher pooled
precision (46.37%) than Day 18 at 480px (39.96%). At 480px it
has higher pooled recall (24.31%), F1 (30.23%) and weak-class
recall (10.53%). Weak-class matches are 2, 1, 127 and 148
respectively for the four cases in the table above.

Dent, scratch and broken-lamp recall improved at both matched
evaluation sizes, but glass-shatter recall decreased slightly;
flat-tire recall improved at 320px and was unchanged at 480px.
No crack ground truth was correctly matched at confidence 0.25
in any configuration. This does not establish zero crack AP or
zero crack recall at every other threshold.

Classification-only and combined classification/localization errors
decreased at both matched sizes, while localization-only errors
increased (11 to 64 at 320px, and 4 to 88 at 480px). Missed
ground truth remains the largest error category across all cases.
The diagnostic event counts depend on the matcher and retained
predictions; they do not establish a single cause of the failures.

Both Day 18 configurations maximized tested pooled F1 at 0.20.
Day 18 at 320px gave the highest tested pooled F1 (30.42%);
Day 18 at 480px gave 30.28% with higher weak-class recall
(13.16% versus 11.66%) at those respective optimal-F1 points.
At 480px, the best tested F1 increased from 16.20% to 30.28%
(+14.08 pp using displayed values), with different selected
confidence thresholds. This is distinct from the fixed-0.25
comparison. Very low thresholds increase recall but generate more
false positives; very high thresholds suppress weak-class recall.

These results favor the Day 18 checkpoint for continued
development. Its 480px evaluation remains the best experimental
configuration by Day 18 validation mAP50-95 (33.89%). Day 19
establishes candidate diagnostic operating points, not new model
weights, a new mAP result or a final deployment threshold.
The models are not yet reliable for unattended inspection.
The reserved 374-image test split remains untouched.

### Generated Reports and Charts

```text
data/processed/evaluation/
    day19_detection_diagnostics/
        checkpoint_threshold_comparison.csv
        per_class_threshold_comparison.csv
        error_type_comparison.csv
        fixed_threshold_comparison.csv
        fixed_threshold_effect.csv
        best_operating_points.csv
        fixed_threshold_error_events.csv
        experiment_settings.json
        error_examples/
        charts/
            confidence_threshold_metrics.png
            precision_recall_operating_points.png
            fixed_threshold_metrics.png
            fixed_threshold_detection_counts.png
            fixed_threshold_class_recall.png
            fixed_threshold_error_distribution.png
            best_operating_points.png
```

The evaluator generated 48 overall threshold records, 288
per-class records, 336 error-type records, four fixed-threshold
records, eight fixed-threshold effect rows and four best-operating
point rows, plus fixed-threshold error events and annotated
examples. All seven charts were generated and reviewed.

The summary values here are from the labeled charts and terminal
output, reported to two decimal places where applicable. Complete
threshold-by-threshold values, per-class counts and timing details
are retained in the local CSV and JSON reports; unreported
individual values have not been estimated from chart curves.

### Reproduction Commands

```powershell
python scripts/compare_detection_diagnostics.py --dry-run
python scripts/compare_detection_diagnostics.py --limit 10
python scripts/compare_detection_diagnostics.py
python scripts/visualize_detection_diagnostics.py
```

The dry run checks the named checkpoints, validation images and
label counts without running inference. The optional smoke test
writes a separate directory. The full comparison preserves earlier
runs; repeated runs use timestamped directories. Use --run-dir with
the visualizer to select a nondefault full evaluation directory.
The visualizer checks count reconciliation, report completeness and
the selected operating points before drawing charts.

---

## Day 20 - Controlled Scale Augmentation Experiment

### Objective and Completed Tasks

Investigate whether a smaller scale augmentation range improves detection
of small and thin damage, particularly dents, scratches and cracks,
without changing other training settings. This is a hypothesis, not an
assumption that weaker augmentation must improve detection quality.

- Reduced scale augmentation from 0.5 to 0.1 at otherwise matching saved training settings.
- Completed six CPU training epochs at 480px with 20% training coverage and verified best.pt and last.pt.
- Evaluated both checkpoints at 320px and 480px on the unchanged original validation split.
- Generated 4 overall, 24 class-wise and 22 scale-effect records and seven charts.
- Day 20 / 480px: 34.05% mAP50-95 and 5.1501% weak-class mean AP50-95.
- All three weak classes improved at 480px, but precision decreased from 65.33% to 44.58%.
- Preserved the Day 18 checkpoint and independent reserved test split.

### Training Configuration

| Parameter | Day 18 | Day 20 |
|-----------|--------|--------|
| Training profile | cpu_pilot_480_20pct_6epochs | cpu_pilot_480_20pct_6epochs_scale01 |
| Initial weights | yolo11n.pt | yolo11n.pt |
| Training fraction | 0.20 | 0.20 |
| Training size | 480px | 480px |
| Epochs | 6 | 6 |
| Batch | 2 | 2 |
| Device / workers | CPU / 0 | CPU / 0 |
| Seed | 42 | 42 |
| Mosaic | 0.0 | 0.0 |
| AMP | False | False |
| Patience | 5 | 5 |
| Scale augmentation | 0.5 | 0.1 |

Saved args.yaml comparisons confirmed only scale, name and save_dir
differed. The runs started independently from the same pretrained
weights; Day 20 was not a continuation of Day 18. The 20% fraction
corresponds to approximately 563 of 2,816 training images, not a
separately verified actual subset count. No dataset partition was changed.

Training profile verification and six CPU epochs completed successfully.
The final logged cumulative training/validation epoch time was
2478.04 seconds (41 min 18.04 s); this is not the total wall-clock
pipeline time including setup and final evaluation.

```text
data/processed/training/cpu_pilot_480_20pct_6epochs_scale01/
    weights/
        best.pt
        last.pt
    args.yaml
    results.csv
```

### Day 20 Epoch-wise Training Metrics

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| 1 | 49.823% | 28.994% | 31.760% | 24.348% |
| 2 | 53.649% | 27.399% | 31.954% | 23.047% |
| 3 | 50.098% | 36.003% | 36.035% | 26.445% |
| 4 | 58.636% | 38.098% | 39.523% | 29.826% |
| 5 | 47.784% | 43.972% | 40.701% | 30.382% |
| 6 | 45.923% | 42.040% | 43.620% | 34.075% |

These are training-log validation metrics, separate from the common
best.pt checkpoint evaluation (34.0500% mAP50-95 at 480px).

### Training and Validation Loss

| Epoch | Train box | Train cls | Train DFL | Val box | Val cls | Val DFL |
|-------|-----------|-----------|-----------|---------|---------|---------|
| 1 | 1.57246 | 3.89777 | 1.71388 | 1.69660 | 3.39206 | 1.76348 |
| 2 | 1.52780 | 2.75029 | 1.63036 | 1.76189 | 2.93039 | 1.80562 |
| 3 | 1.45192 | 2.43277 | 1.57344 | 1.75054 | 2.78640 | 1.80697 |
| 4 | 1.39110 | 2.19909 | 1.52504 | 1.65897 | 2.52852 | 1.68409 |
| 5 | 1.29528 | 1.96805 | 1.43910 | 1.62931 | 2.41780 | 1.66990 |
| 6 | 1.18991 | 1.79216 | 1.37784 | 1.54736 | 2.30569 | 1.62641 |

Training loss declined; validation loss generally declined and mAP rose
after epoch two. Precision fluctuated and ended lower than Day 18.
The six-epoch curves do not establish absence of overfitting or
generalization. Compare loss types separately.

### Controlled Evaluation Settings

| Setting | Value |
|---------|-------|
| Dataset / split | Original YOLO CarDD / val |
| Validation images / annotations | 810 / 1744 |
| Evaluation resolutions | 320px, 480px |
| Classes | 6 |
| Device / batch / workers | CPU / 2 / 0 |
| Confidence filter | 0.001 |
| NMS IoU | 0.70 |
| Maximum detections | 300 |
| Rectangular validation | True |
| Test-time augmentation | False |
| Plots / JSON export | False / False |

The comparison script verifies the six class names and annotation totals,
the original dataset paths, checkpoint existence, and controlled training
arguments. It saves checkpoint SHA-256 hashes, software versions and all
evaluation settings. Ultralytics 8.4.251, Python 3.11.9 and
PyTorch 2.16.0+cpu ran on an Intel Core i7-7600U. All four evaluations
took 336.60 seconds in total. NMS IoU is not the AP matching IoU.

### Overall Controlled Comparison

| Checkpoint | Scale | Eval (px) | Precision | Recall | mAP50 | mAP50-95 | Weak mean AP50-95 | Inference (ms/image) |
|------------|-------|-----------|-----------|--------|-------|----------|-------------------|----------------------|
| Day 18 | 0.5 | 320 | 60.20% | 41.35% | 40.63% | 31.7290% | 4.0640% | 51.39 |
| Day 18 | 0.5 | 480 | 65.33% | 40.70% | 42.23% | 33.8865% | 4.1185% | 79.21 |
| Day 20 | 0.1 | 320 | 49.92% | 40.71% | 39.68% | 30.0148% | 4.2210% | 51.13 |
| Day 20 | 0.1 | 480 | 44.58% | 42.77% | 43.62% | 34.0500% | 5.1501% | 78.97 |

Values are rounded as reported by the completed validation comparison.
Day 18 detection metrics reproduce its earlier evaluation to the shown
precision; CPU timings vary between runs. Inference time excludes
preprocessing and postprocessing. Precision and recall are Ultralytics
validation metrics, not the pooled fixed-confidence diagnostics from Day 19.

### Weak-Class AP50-95

| Weak class | D18 / 320 | D18 / 480 | D20 / 320 | D20 / 480 |
|------------|-----------|-----------|-----------|-----------|
| Dent | 6.127% | 4.764% | 5.968% | 5.416% |
| Scratch | 5.775% | 6.920% | 5.811% | 8.839% |
| Crack | 0.290% | 0.671% | 0.884% | 1.196% |
| Unweighted weak-class mean | 4.064% | 4.119% | 4.221% | 5.150% |

These are AP50-95 values from the labeled chart, not per-class accuracy.

### Effect of Reduced Scale Augmentation

| Category / metric (AP50-95) | 320px eval (pp) | 480px eval (pp) |
|----------------------------|-----------------|-----------------|
| Dent | -0.1590 | +0.6514 |
| Scratch | +0.0359 | +1.9187 |
| Crack | +0.5942 | +0.5246 |
| Glass shatter | -3.5663 | -0.9010 |
| Lamp broken | -2.8908 | -2.5880 |
| Tire flat | -4.2994 | +1.3755 |
| Weak-class mean | +0.1570 | +1.0316 |
| Overall mAP50-95 | -1.7142 | +0.1635 |

Changes are Day 20 minus Day 18 at the same evaluation size,
in percentage points (pp), rounded from the heatmap. Full-precision
overall and per-class AP50 and AP50-95 records are retained locally;
unlabeled per-class values are not estimated from bar heights.

### Findings and Model Selection

At 480px the overall mAP50-95 rose by 0.1635 pp from 33.8865% to
34.0500%. The weak-class mean increased by 1.0316 pp from 4.1185%
to 5.1501% (about 25.05% relative). All three weak classes improved.
Scratch showed the largest absolute weak-class gain (+1.9187 pp).
Crack remained very weak at 1.196% AP50-95. Tire flat also improved;
glass shatter and lamp broken declined. Precision fell by approximately
20.75 pp while recall rose by about 2.07 pp.

At 320px evaluation, the weak-class mean improved slightly but dent,
glass shatter, lamp broken and tire flat AP declined. Overall mAP50-95
fell by 1.7142 pp. CPU forward-pass timing was similar at each size,
with no verified systematic speed improvement.

Day 20 at 480px is the best experimental configuration so far by
validation mAP50-95 and weak-class mean AP. Retain Day 18 as the
higher-precision reference and its previously measured confidence
operating points. Day 20 requires its own confidence diagnostics;
the Day 19 threshold findings do not transfer automatically.
One run per scale setting cannot establish robustness across seeds.
No independent test split or production reliability evaluation
was performed.

### Generated Reports and Charts

```text
data/processed/evaluation/day20_scale_augmentation/
    checkpoint_augmentation_comparison.csv
    checkpoint_per_class_comparison.csv
    scale_augmentation_effect.csv
    experiment_settings.json
    validation_runs/
    charts/
        overall_metric_comparison.png
        per_class_ap_comparison.png
        weak_class_ap_comparison.png
        scale_augmentation_effect.png
        inference_time_comparison.png
        epoch_metric_comparison.png
        training_validation_loss.png
```

### Reproduction Commands

```powershell
python scripts/train_model.py --profile cpu_pilot_480_20pct_6epochs_scale01 --dry-run
python scripts/train_model.py --profile cpu_pilot_480_20pct_6epochs_scale01
python scripts/compare_scale_augmentation.py --dry-run
python scripts/compare_scale_augmentation.py
python scripts/visualize_scale_augmentation.py
```

Earlier training runs are preserved. Repeat evaluations use timestamped
directories; pass --run-dir to the visualizer when appropriate.
The visualizer reads existing reports and both training logs and performs
no training or inference.

---

## Day 21 - Controlled Confidence Optimization

### Objectives and Completed Tasks

- Compared the existing Day 18 and Day 20 checkpoints using
  a controlled validation-only 2 x 2 evaluation.
- Evaluated twelve confidence thresholds for each checkpoint/resolution
  case and compared the common fixed threshold of 0.25.
- Verified that the historical Day 19 baseline check matched.
- Generated and reviewed eight confidence optimization charts.
- Selected the best tested pooled-F1 operating point per case.
- No model retraining, new dataset subsets or annotation changes.

### Evaluation Settings and Method

| Parameter | Value |
| --- | --- |
| Checkpoints | Day 18 cpu_pilot_480_20pct_6epochs best.pt; Day 20 cpu_pilot_480_20pct_6epochs_scale01 best.pt |
| Training scale | 0.5 (Day 18); 0.1 (Day 20) |
| Training conditions | 480px, 20% training coverage, six CPU epochs per checkpoint |
| Evaluation resolution | 320 and 480 pixels per checkpoint |
| Dataset | Original validation split only: 810 images / 1744 annotations per case |
| Device | CPU |
| Confidence settings | 0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90 |
| Fixed comparison confidence | 0.25 |
| Correct-match / lower diagnostic IoU | 0.50 / 0.10 |
| NMS IoU / max detections | 0.70 / 300 per image |
| Additional training | None |

The saved diagnostics use retained post-NMS detections obtained at
minimum confidence 0.01, filtered and re-matched at each tested
threshold using the existing class-aware one-to-one matching method.
Pooled precision = TP / (TP + FP); pooled recall = TP / (TP + FN);
pooled F1 = 2TP / (2TP + FP + FN). Pooled weak-class recall is the
number of correctly matched dent, scratch and crack annotations
divided by their combined 1406 ground truths. Paired classification
or localization errors contribute one FP and one FN.
These are fixed-confidence diagnostics, not official Ultralytics
AP/mAP or the validation precision/recall metrics reported on Day 20.

### Fixed-Confidence Comparison (0.25)

| Checkpoint / evaluation | Predictions | TP | FP | FN | Pooled precision | Pooled recall | Pooled F1 | Weak-class recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Day 18 / 320px | 826 | 383 | 443 | 1361 | 46.37% | 21.96% | 29.81% | 9.03% |
| Day 18 / 480px | 1061 | 424 | 637 | 1320 | 39.96% | 24.31% | 30.23% | 10.53% |
| Day 20 / 320px | 670 | 336 | 334 | 1408 | 50.15% | 19.27% | 27.84% | 9.18% |
| Day 20 / 480px | 1046 | 467 | 579 | 1277 | 44.65% | 26.78% | 33.48% | 14.15% |

### Fixed-Confidence Class Recall (0.25)

| Category | Validation annotations | D18 / 320 | D18 / 480 | D20 / 320 | D20 / 480 |
| --- | --- | --- | --- | --- | --- |
| Dent | 501 | 6.39% | 4.79% | 6.59% | 9.38% |
| Scratch | 728 | 13.05% | 17.03% | 12.77% | 20.88% |
| Crack | 177 | 0.00% | 0.00% | 1.69% | 0.00% |
| Glass shatter | 135 | 89.63% | 91.85% | 71.11% | 94.81% |
| Lamp broken | 141 | 59.57% | 69.50% | 53.19% | 62.41% |
| Tire flat | 62 | 82.26% | 87.10% | 58.06% | 83.87% |

### Fixed-Confidence Error Events (0.25)

| Diagnostic event | D18 / 320 | D18 / 480 | D20 / 320 | D20 / 480 |
| --- | --- | --- | --- | --- |
| Classification | 43 | 59 | 39 | 56 |
| Localization | 64 | 88 | 62 | 87 |
| Classification + localization | 52 | 81 | 47 | 65 |
| Extra overlapping prediction | 56 | 84 | 32 | 89 |
| Unmatched prediction | 228 | 325 | 154 | 282 |
| Missed ground truth | 1202 | 1092 | 1260 | 1069 |

### Fixed-Confidence Change (Day 20 minus Day 18)

| Metric | 320px evaluation (pp) | 480px evaluation (pp) |
| --- | --- | --- |
| Pooled precision | +3.78 | +4.68 |
| Pooled recall | -2.69 | +2.47 |
| Pooled F1 | -1.97 | +3.25 |
| Weak-class recall | +0.14 | +3.63 |

Changes are from the labeled effect heatmap in percentage points (pp),
at the same evaluation size and confidence. Positive changes indicate
higher metric values.

### Best Tested Pooled-F1 Operating Points

| Checkpoint / evaluation | Best tested confidence | Pooled F1 | Weak-class recall |
| --- | --- | --- | --- |
| Day 18 / 320px | 0.20 | 30.42% | 11.66% |
| Day 18 / 480px | 0.20 | 30.28% | 13.16% |
| Day 20 / 320px | 0.15 | 29.57% | 13.09% |
| Day 20 / 480px | 0.20 | 33.60% | 17.14% |

### Findings and Model Selection

At confidence 0.25 and 480px, Day 20 improved all four pooled
metrics relative to Day 18. It produced 43 additional true
positives, 58 fewer false positives and 43 fewer false negatives.
Weak-class correct matches increased from 148 to 199 out of 1406.
Dent, scratch and glass-shatter recall improved; lamp-broken and
tire-flat recall declined. No cracks were correctly matched at
480px at confidence 0.25 for either checkpoint.

At 320px, Day 20 precision increased by 3.78 pp but pooled recall
and F1 fell by 2.69 and 1.97 pp. It detected three cracks at
confidence 0.25 (1.69% recall of 177); Day 18 detected none.
The 320px regression means reduced scale augmentation is not
uniformly beneficial across resolutions or damage classes.

Missed ground truth is still the largest diagnostic event category:
1069 events for Day 20 / 480px at 0.25. This event count is not
the full false-negative count (1277), because paired classification
and/or localization errors also contribute to false negatives.

The best tested Day 20 / 480px setting was confidence 0.20:
pooled F1 33.60% and weak-class recall 17.14%. Compared with the
Day 18 / 480px best tested setting (also 0.20), reported F1 and
weak-class recall improved by approximately 3.32 and 3.98 pp.
At 320px the best tested F1 declined from 30.42% to 29.57%,
despite weak-class recall improving at the selected thresholds.

Retain Day 20 / 480px / confidence 0.20 as the leading
experimental diagnostic configuration and Day 18 as a
comparison reference. Selection maximized pooled F1 over the
12 tested settings, not necessarily over all possible thresholds.
The Day 20 checkpoint's earlier validation AP/mAP measurements
remain separate from these fixed-confidence results. Threshold
tuning cannot recover missing image features or prove deployment
reliability. The same validation split was used for selection;
the reserved test split has not been evaluated independently.

### Generated Reports and Charts

Core reports verified by the Day 21 visualization script:

```text
data/processed/evaluation/day21_confidence_optimization/
    checkpoint_threshold_comparison.csv
    per_class_threshold_comparison.csv
    error_type_comparison.csv
    fixed_threshold_comparison.csv
    fixed_threshold_effect.csv
    best_operating_points.csv
    experiment_settings.json
    charts/
        confidence_threshold_metrics.png
        precision_recall_operating_points.png
        fixed_threshold_metrics.png
        fixed_threshold_detection_counts.png
        fixed_threshold_class_recall.png
        fixed_threshold_error_distribution.png
        best_operating_points.png
        fixed_threshold_effect.png
```

The visualizer checks 48 overall threshold records, 288 class
records and 336 error-type records, plus four fixed-threshold
summaries, eight effect rows and four best-F1 summaries.
All eight charts were generated and reviewed. Complete
threshold-by-threshold records are retained locally. The tables
above reproduce reported values; no unlabeled points have been
estimated from plots. Rounding of chart labels can cause a 0.01 pp
difference when subtracting displayed percentages.

To regenerate charts from the full saved evaluation:

```powershell
python scripts/visualize_confidence_optimization.py
```

Use --run-dir to select a different full evaluation directory.
The visualizer does not train the model or run inference.

---

## Day 22 - Weak-Class Failure and Crack Detection Analysis

### Objective and Controlled Setup

Investigate whether weak-class detection failures, especially cracks,
are associated with low confidence, incorrect classification, poor
localization and projected bounding-box dimensions. Day 22 reuses the
Day 20 checkpoint; it does not introduce a new model.

| Parameter | Setting |
|-----------|---------|
| Checkpoint | Day 20 cpu_pilot_480_20pct_6epochs_scale01 best.pt |
| Training conditions | 480px, six CPU epochs, 20% fraction, scale 0.1 |
| Evaluation size | 480px |
| Dataset | Original validation split only |
| Validation images / annotations | 810 / 1744 |
| Dent / scratch / crack annotations | 501 / 728 / 177 |
| Other classes | 135 glass shatter, 141 lamp broken, 62 tire flat |
| Confidence thresholds | 0.01, 0.05, 0.10, 0.20, 0.25 |
| Correct-match IoU / lower diagnostic IoU | 0.50 / 0.10 |
| NMS IoU / max detections | 0.70 / 300 per image |
| Device | CPU |
| Training / label changes | None |
| Day 21 baseline check | Match |

Inference obtains retained post-NMS detections at minimum confidence
0.01 once per image. Higher confidence settings filter these retained
detections and re-run the existing Day 14 class-aware one-to-one
matcher. The Day 15 pooled metric definitions are reused. For every
threshold, each ground truth receives exactly one diagnostic event.
False-positive counts are based on predicted classes, while recall is
based on ground-truth classes. The paired classification/localization
events may contribute both a false positive and a false negative.
The retained detections are not raw pre-NMS output.

The dry run and 10-image smoke test succeeded. All five full-run
overall and class count comparisons matched the corresponding Day 21
Day 20 / 480px records. The visualizer reconciled 5 overall rows,
30 class rows, 8720 per-annotation records (1744 x 5), 200 size-stratum
rows and 177 crack transition rows. Seven charts were generated
and reviewed. This is a fixed-confidence diagnostic experiment,
not new AP/mAP evaluation or independent test evidence.

### Crack Confidence Sensitivity

| Confidence | Crack TP / GT | Crack FP | Crack recall | Crack diagnostic precision |
|------------|---------------|----------|--------------|----------------------------|
| 0.01 | 30 / 177 | 1442 | 16.95% | 2.04% |
| 0.05 | 9 / 177 | 96 | 5.08% | 8.57% |
| 0.10 | 4 / 177 | 15 | 2.26% | 21.05% |
| 0.20 | 0 / 177 | 1 | 0.00% | 0.00% |
| 0.25 | 0 / 177 | 0 | 0.00% | Undefined (no crack predictions) |

The precision column is calculated as TP / (TP + FP) from the reported
counts, rather than an official Ultralytics validation metric.
At 0.01, 30 correct crack matches are accompanied by 1442 false
positive crack predictions. The much lower false-positive counts at
higher thresholds come with a substantial loss of recall.
At the Day 21 best tested pooled-F1 operating point (0.20), crack
recall is still zero. No predicted crack survives at 0.25.

### Crack Recovery and Diagnostic Errors

| Highest tested correct-match confidence | Unique crack annotations |
|-----------------------------------------|--------------------------|
| 0.01 | 21 |
| 0.05 | 5 |
| 0.10 | 4 |
| 0.20 | 0 |
| 0.25 | 0 |
| Never correctly matched | 147 |
| Total | 177 |

Only 30 of 177 crack annotations (16.95%) were correctly matched
at any tested confidence. The remaining 147 (83.05%) were never
correctly matched. The highest tested correct-match confidence is
a per-annotation diagnostic category, not an individual raw model score.

| Ground-truth diagnostic outcome | Confidence 0.01 | Confidence 0.05 | Confidence 0.25 |
|---------------------------------|-----------------|-----------------|-----------------|
| True positive | 30 | 9 | 0 |
| Classification error | 22 | 10 | 2 |
| Localization error | 37 | 12 | 0 |
| Classification + localization error | 33 | 39 | 5 |
| Missed ground truth | 55 | 107 | 170 |
| Total | 177 | 177 | 177 |

The counts at 0.01 and 0.05 come from the labeled error chart;
0.25 values come from terminal output. All 177 cracks are false
negatives at 0.25; 170 are specifically missed-ground-truth events,
while 7 are paired diagnostic errors. The distinction is important:
the missed-ground-truth event count is not the total FN count.
At 0.25, 170 / 177 (96.05%) are unpaired missed ground truths.

### Size-Stratified Weak-Class Recall

Projected dimensions use aspect-ratio-preserving scaling to the
requested 480px input size. A small ground-truth box has projected
area below 1024 square pixels; a thin box has a projected shorter
side below 16 pixels. These are project-specific diagnostic boundaries,
not official COCO size AP definitions or physical damage severity.
Small and thin strata are separate comparisons and may overlap.

The entries show correct matches / number of ground truths
(recall percentage). Counts at 0.01 are taken from the two labeled
size-stratified charts; counts at 0.25 are from the terminal output.

| Category | Projected area (px^2) | Confidence 0.01 | Confidence 0.25 |
|----------|----------------|-----------------|-----------------|
| Dent | >= 1024 | 237/475 (49.89%) | 47/475 (9.89%) |
| Dent | < 1024 | 1/26 (3.85%) | 0/26 (0.00%) |
| Scratch | >= 1024 | 425/696 (61.06%) | 151/696 (21.70%) |
| Scratch | < 1024 | 7/32 (21.88%) | 1/32 (3.12%) |
| Crack | >= 1024 | 14/102 (13.73%) | 0/102 (0.00%) |
| Crack | < 1024 | 16/75 (21.33%) | 0/75 (0.00%) |

| Category | Projected shorter side (px) | Confidence 0.01 | Confidence 0.25 |
|----------|----------------|-----------------|-----------------|
| Dent | >= 16 | 238/491 (48.47%) | 47/491 (9.57%) |
| Dent | < 16 | 0/10 (0.00%) | 0/10 (0.00%) |
| Scratch | >= 16 | 430/709 (60.65%) | 152/709 (21.44%) |
| Scratch | < 16 | 2/19 (10.53%) | 0/19 (0.00%) |
| Crack | >= 16 | 23/122 (18.85%) | 0/122 (0.00%) |
| Crack | < 16 | 7/55 (12.73%) | 0/55 (0.00%) |


At confidence 0.25, only one of the 133 small weak-class annotations
was correctly matched (one scratch), and none of the 84 thin
weak-class annotations was correctly matched. These two groups
may overlap and must not be added as independent counts.
Dent and scratch recall is lower for the smaller and thinner strata.
Crack recall is zero in both size groups at 0.25.
At confidence 0.01, small cracks (16/75) actually have higher
observed recall than larger cracks (14/102); thinner cracks (7/55)
have lower observed recall than the longer-short-side group (23/122).
The geometry scatter plot also shows failures among larger cracks.
Thus size alone is not an adequate explanation. Stratum sizes differ
and some groups are small, so these associations are descriptive.

### Interpretation and Next Experiment

The confidence sweep identifies a trade-off between crack recall
and false positives; lowering confidence alone does not solve this
failure. The minimum-confidence best-overlap histogram shows many
crack annotations with low IoU to retained crack predictions, and
different distributions for same-class and any-class predictions.
This independent best IoU is not the one-to-one matching result,
nor evidence about pre-NMS predictions. The plotted distributions
are qualitative here; unlabeled bin counts and curve values have
not been estimated.

Keep Day 20 / 480px as the best current experimental checkpoint by
validation mAP50-95 (34.05%); Day 21's best tested pooled F1 is still
33.60% at confidence 0.20. No new general-purpose operating point
or production threshold was established on Day 22. The next
recommended controlled experiment is to audit weak-class training
representation and investigate a crack-focused training strategy,
with the same original validation split and preserved reserved
test split. These findings do not establish the causes of failures
or guarantee that a specific training change will improve them.

### Generated Local Reports and Charts

```text
data/processed/evaluation/day22_weak_class_failures/
    ground_truth_details.csv
    size_stratified_recall.csv
    threshold_summary.csv
    per_class_threshold_summary.csv
    crack_threshold_transitions.csv
    experiment_settings.json
    crack_examples/
    charts/
        weak_class_confidence_recall.png
        crack_error_breakdown.png
        weak_class_area_recall.png
        weak_class_thin_recall.png
        crack_confidence_recovery.png
        crack_best_overlap_distribution.png
        crack_geometry_vs_detection.png
```

### Reproduction Commands

```powershell
python scripts/analyze_weak_class_failures.py --dry-run
python scripts/analyze_weak_class_failures.py --limit 10
python scripts/analyze_weak_class_failures.py
python scripts/visualize_weak_class_failures.py
```

The optional smoke test uses the first ten sorted validation images
and writes a separate report directory. The full run preserves any
existing output directory by using a timestamped directory when needed.
Use --run-dir with the visualizer to select a different completed full
run; --baseline-dir selects a different compatible full Day 21 report
directory for analysis. The visualizer does not run inference or train
the model.

---

## Day 23 - Training Dataset Representation Audit

### Objective and Method

Day 22 found persistent crack detection failures even at very low confidence,
motivating an audit of training-subset representation rather than another
threshold adjustment. Day 23 used only the original TRAIN split: 2,816
images and 6,211 raw YOLO annotation rows. No new subset was created;
validation and reserved test images and annotations were not scanned or
modified. No inference, training or weight changes were performed.

The audit read the Day 20 args.yaml and checked the installed Ultralytics
8.4.251 BaseDataset.get_img_files implementation. For the 0.2 float fraction,
the loader sorts accepted image paths lexicographically and takes the
first max(1, round(N * fraction)) paths. The current on-disk candidate
subset was therefore the first 563 sorted paths, not a randomly sampled
20% subset. Seed 42 does not randomize this initial path truncation.
The first and last selected names were 000001.jpg and 000800.jpg.
Day 20 settings were six epochs, 480px nominal image size, scale 0.1,
fraction 0.2 and seed 42. The audit does not establish the exact
historical effective training samples after loader checks or augmentation.

### Dataset Coverage

| Group | Images | Raw annotations | Weak-class rows |
|---|---:|---:|---:|
| Full training | 2,816 | 6,211 | 5,017 |
| Reconstructed pilot | 563 | 1,191 | 828 |
| Unselected | 2,253 | 5,020 | 4,189 |

Actual image coverage: 19.9929%; total annotation coverage: 19.18%.

| Class | Full rows | Pilot rows | Annotation coverage | Full images containing class | Pilot images containing class |
|---|---:|---:|---:|---:|---:|
| Dent | 1,806 | 336 | 18.60% | 1,242 | 206 |
| Scratch | 2,560 | 383 | 14.96% | 1,507 | 222 |
| Crack | 651 | 109 | 16.74% | 434 | 75 |
| Glass shatter | 475 | 143 | 30.11% | 469 | 143 |
| Lamp broken | 494 | 120 | 24.29% | 489 | 118 |
| Tire flat | 225 | 100 | 44.44% | 219 | 97 |

Coverage is selected rows divided by full training rows for a class.
An image can contain multiple damage categories; counts of images
containing individual classes are not mutually exclusive.

| Group | Pilot / full annotation rows | Coverage |
|---|---:|---:|
| Weak (dent, scratch, crack) | 828 / 5,017 | 16.50% |
| Other (glass shatter, lamp broken, tire flat) | 363 / 1,194 | 30.40% |

All three weak classes fall below the 19.99% image fraction benchmark;
the remaining three exceed it. Tire flat is strongly overrepresented
relative to its full-training count, while scratch has the lowest
proportional coverage despite being the most abundant training class.
The cumulative annotation plot confirms that sorted image order is
nonuniform by class. This is a descriptive representation mismatch,
not a statistical test or proof of why the detector fails.

### Weak-Class Geometry Coverage

Box dimensions use a nominal isotropic projection to 480px before
augmentation. Small means area below 1,024 px²; thin means shorter
side below 16 px. These are separate, potentially overlapping bins.

| Class | Small: pilot / full | Small coverage | Other area coverage | Thin: pilot / full | Thin coverage | Other shorter-side coverage |
|---|---:|---:|---:|---:|---:|---:|
| Dent | 30 / 98 | 30.61% | 306 / 1708 (17.92%) | 17 / 54 | 31.48% | 319 / 1752 (18.21%) |
| Scratch | 35 / 187 | 18.72% | 348 / 2373 (14.66%) | 18 / 118 | 15.25% | 365 / 2442 (14.95%) |
| Crack | 44 / 259 | 16.99% | 65 / 392 (16.58%) | 33 / 184 | 17.93% | 76 / 467 (16.27%) |

Small and thin dent bins have higher coverage than their complementary
bins. Crack coverage is below the overall image fraction in both
size stratifications, but small and thin crack coverage is not lower
than their complementary bins. Thus the representation issue is not
exclusively a small- or thin-object sampling problem. Projected box
geometry is not physical damage size, crack width or severity.

### Verification and Findings

- Duplicate annotation rows: 0; out-of-bounds boxes: 0; orphan labels: 0.
- Verified three group, 18 class, 72 size, 2,816 image and 6,211 annotation rows.
- Selected candidate manifest SHA256 consistency check matched.
- Both dry runs and full scripts completed successfully; seven charts generated.
- Image headers and label syntax were checked; full image decoding,
  duplicate image content, annotation completeness and semantic label
  quality were not established.
- Candidate coverage concerns raw annotation rows, not necessarily
  effective training targets after filtering and augmentation.
- No change in measured model performance: Day 20 remains the best
  tested checkpoint by validation mAP50-95 (34.05%), and the Day 21
  best tested pooled F1 remains 33.60% at 480px, confidence 0.20.
- Day 22 crack recall remains 0% at 0.20 and 0.25, and only 16.95%
  at 0.01 with 1,442 crack false positives.

### Generated Reports and Charts

```text
data/processed/evaluation/day23_training_dataset_audit/
    group_summary.csv
    class_coverage.csv
    size_distribution.csv
    image_manifest.csv
    annotation_geometry.csv
    experiment_settings.json
    charts/
        class_annotation_coverage.png
        selected_vs_unselected_annotations.png
        class_annotation_composition.png
        class_image_and_annotation_coverage.png
        weak_class_geometry_coverage.png
        weak_vs_other_annotation_coverage.png
        sorted_order_annotation_accumulation.png
```

### Reproduction Commands

```powershell
python scripts/audit_training_dataset.py --dry-run
python scripts/audit_training_dataset.py
python scripts/visualize_training_dataset_audit.py --dry-run
python scripts/visualize_training_dataset_audit.py
```

The audit reconstructs candidate training paths and reads original training
image headers and labels. The visualizer validates audit reports without
inference or training; use --report-dir for a different report directory.
Dry runs create no reports or charts, respectively. The default full runs
write into the Day 23 output directory, so retain a copy of the original
reports before rerunning if historical results must be preserved.

### Next Experiment

Plan a deterministic, explicit class-aware selection of exactly 563
unique original training images, with all six classes represented.
Assess class and geometry coverage before training. For a later
controlled comparison, use the explicit manifest with fraction 1.0
(to avoid another truncation), the same initial pretrained weights,
480px, six epochs, seed 42 and Day 20 scale 0.1, and hold all other
training and validation settings constant where possible. Compare
overall and per-class AP, fixed-confidence diagnostics and weak-class
recall against Day 20. Maintain original splits and reserve test data
for independent final evaluation. This is a proposed experiment;
improvements have not yet been demonstrated.

---

## Day 24 - Class-Aware Training Subset Selection

### Objective and Controlled Design

Day 23 identified unequal representation in the current sorted-path
reconstruction of the Day 20 pilot. Day 24 created a deterministic
class-aware selection using the original TRAIN split only. The goal
was proportional coverage of the original training distribution and
weak-class geometry at the same image budget, not equal annotation
counts per class or oversampling by duplication.

All three candidate subsets contain 563 unique images out of 2,816
(19.9929%), drawn from the same 6,211 original training annotation rows:

- Day 20 sorted: current reconstruction of the historical fraction-based
  pilot, taking the first 563 sorted paths.
- Seeded random: a random selection of 563 training images (seed 42).
- Day 24 class-aware: same-budget selection optimized with 100,000
  seeded swap proposals, accepting 108 swaps.

Ultralytics version: 8.4.251. The training-only objective uses weighted
squared relative deviation from proportional feature targets (target =
full feature count × 563 / 2,816). Features include annotation counts
for each class (weights 5 for dent, scratch and crack; 4 for the other
classes), image counts containing each class (weight 2), small and
thin weak-class annotation counts (weight 1 each) and empty-label
image count (weight 1). Lower scores mean closer agreement with
these specified representation targets; the score is not a training
loss or detection metric. This is a seeded heuristic, not proof of
a globally optimal subset.

### Same-Budget Class Annotation Coverage

| Damage class | Full train rows | Day 20 sorted | Seeded random | Day 24 class-aware |
|---|---:|---:|---:|---:|
| Dent | 1,806 | 336 (18.60%) | 374 (20.71%) | 361 (19.99%) |
| Scratch | 2,560 | 383 (14.96%) | 454 (17.73%) | 512 (20.00%) |
| Crack | 651 | 109 (16.74%) | 135 (20.74%) | 130 (19.97%) |
| Glass shatter | 475 | 143 (30.11%) | 85 (17.89%) | 95 (20.00%) |
| Lamp broken | 494 | 120 (24.29%) | 106 (21.46%) | 99 (20.04%) |
| Tire flat | 225 | 100 (44.44%) | 46 (20.44%) | 45 (20.00%) |

Coverage is the number of selected raw annotation rows for each class
divided by the corresponding full-training count. All Day 24 class
annotation coverages fall between 19.97% and 20.04%. Scratch and crack
counts improve relative to the Day 20 reconstruction; glass shatter,
lamp broken and tire flat counts decrease toward proportional coverage.

### Subset Summary

| Metric | Day 20 sorted | Seeded random | Day 24 class-aware |
|---|---:|---:|---:|
| Unique training images | 563 | 563 | 563 |
| Raw annotation rows | 1,191 | 1,200 | 1,242 |
| Overall annotation coverage | 19.18% | 19.32% | 20.00% |
| Weak-class rows (dent, scratch, crack) | 828 | 963 | 1,003 |
| Weak-class coverage (of 5,017 rows) | 16.50% | 19.19% | 19.99% |
| Other-class rows | 363 | 237 | 239 |
| Other-class coverage (of 1,194 rows) | 30.40% | 19.85% | 20.02% |
| Empty-label images | 0 | 0 | 0 |
| Shared with Day 20 reconstructed manifest | 563 | 118 | 121 |
| Representation objective (lower is better) | 12.194780 | 0.322824 | 0.002448 |

Day 24 includes 51 more raw annotation rows and 175 more weak-class
rows than the reconstructed Day 20 subset (+21.14% relative weak-class
row count), with no increase in the unique image count. It includes
442 images outside the reconstructed Day 20 subset and retains 121.
The random comparator already improves proportional representation
relative to sorted paths; optimization further reduces the chosen
representation error. Neither comparison measures model accuracy.

### Class Image Coverage

| Class | Day 20 sorted | Seeded random | Day 24 class-aware |
|---|---:|---:|---:|
| Dent | 16.59% | 21.26% | 19.97% |
| Scratch | 14.73% | 18.91% | 20.04% |
| Crack | 17.28% | 20.97% | 19.82% |
| Glass shatter | 30.49% | 18.12% | 20.26% |
| Lamp broken | 24.13% | 21.68% | 20.04% |
| Tire flat | 44.29% | 20.09% | 19.63% |

These ratios compare the selected images containing a given class
with all training images containing that class. An image may contain
multiple classes, so the ratios are not disjoint image shares.

### Weak-Class Geometry Coverage

Nominal 480px projected bounding boxes: small = area below 1,024 px²;
thin = shorter side below 16 px. These bins can overlap and do not
measure physical damage size, width or severity.

| Class | Geometry | Day 20 selected / full | Day 24 selected / full |
|---|---|---:|---:|
| Dent | Small | 30 / 98 (30.61%) | 20 / 98 (20.41%) |
| Dent | Thin | 17 / 54 (31.48%) | 11 / 54 (20.37%) |
| Scratch | Small | 35 / 187 (18.72%) | 37 / 187 (19.79%) |
| Scratch | Thin | 18 / 118 (15.25%) | 24 / 118 (20.34%) |
| Crack | Small | 44 / 259 (16.99%) | 52 / 259 (20.08%) |
| Crack | Thin | 33 / 184 (17.93%) | 37 / 184 (20.11%) |

Small and thin scratch/crack counts rise relative to Day 20, while
small and thin dent counts decline to approximately proportional
coverage. No conclusion about future detection performance follows
from these coverage changes.

### Manifest and Verification

- Day 23 report and candidate manifest consistency checks matched.
- Original training headers, labels and geometry were rechecked
  against the Day 23 reports in the full subset generation run.
- Dry-run and full-run selected relative manifest SHA256 matched:
  `3966c5ec40d51d4111867e2a62b8056a89047462a15dad5f37249f500ae447f6`.
- The installed loader verified exactly 563 unique training images
  from the explicit list.
- Nine generated report/manifest/configuration files were checked
  for consistency; the visualization validates three subset summaries,
  18 class rows, 72 geometry rows, 57 objective-feature rows and
  2,816 image-selection rows.
- Seven charts were generated and reviewed after successful visualization.
- No training, inference or weight changes were made; the original
  image/label files and validation/test splits were preserved. Validation
  and reserved test images/labels were not scanned for subset selection.

### Generated Reports and Charts

```text
data/processed/evaluation/day24_class_aware_subset/
    subset_summary.csv
    class_coverage.csv
    geometry_coverage.csv
    objective_features.csv
    image_selection.csv
    experiment_settings.json
    selected_images_relative.txt
    train_class_aware.txt
    data_class_aware.yaml
    charts/
        class_annotation_coverage.png
        class_image_coverage.png
        annotation_composition.png
        weak_vs_other_coverage.png
        weak_class_geometry_coverage.png
        representation_objective.png
        subset_image_overlap.png
```

### Reproduction Commands

```powershell
python scripts/create_class_aware_subset.py --dry-run
python scripts/create_class_aware_subset.py
python scripts/visualize_class_aware_subset.py --dry-run
python scripts/visualize_class_aware_subset.py
```

Run from the project root with the existing environment activated and
the Day 23 audit reports present. Dry runs create no outputs.
Preserve existing reports; the visualizer rejects an existing output
directory by default. A separate report or chart output directory can be
specified using its --report-dir or --output-dir option.

The generated data_class_aware.yaml points to the explicit training
list and retains the original validation/test paths and six class IDs.
The loader list contains machine-local paths; regenerate it if the
dataset moves. Keep the relative manifest and its SHA256 for identity
verification. Do not commit local datasets, generated reports,
absolute-path manifests or weights.

### Limitations and Next Experiment

Day 24 optimizes representation of the original training distribution,
not semantic annotation quality, globally optimal sampling, or
equal class frequencies. Header/label/geometry checks do not establish
full image-byte identity or semantic label correctness. The images
and raw annotation counts differ between samples, despite the same
image budget; effective training targets can differ after loader
filtering and augmentation.

At the end of Day 24, the plan for Day 25 was to test the new manifest by training a fresh YOLO11n pilot
from the same initial pretrained checkpoint, not by fine-tuning the
Day 20 checkpoint. Use the generated YAML, fraction 1.0 (use all 563
listed images; fraction 0.2 would truncate the list again), 480px,
six epochs, seed 42, scale 0.1, CPU, and all remaining Day 20 settings
as closely as possible. Verify actual arguments, loaded image count
and dataset identity; retain a separate new run directory. Compare
checkpoint performance at 320px and 480px on the unchanged validation
split (810 images / 1,744 annotations), including overall/per-class
AP, weak-class mean AP and matched diagnostic recall/F1 at common
confidence and IoU settings. A seeded random training control and
additional seeds would strengthen interpretation if compute allows.
Reserve the independent test split for final evaluation.

No new detection result is available on Day 24. Day 20 remains the
highest tested validation mAP50-95 checkpoint (34.05% at 480px;
weak-class mean AP50-95 5.1501%). The best previously tested diagnostic
operating point remains Day 20 / 480px / confidence 0.20 (pooled F1
33.60%, weak-class recall 17.14%); crack recall was zero at confidence
0.20 and 0.25 in Day 22. A better representation objective does not
guarantee improved detector performance or production readiness.

---

## Day 25 - Controlled Class-Aware Training and Checkpoint Evaluation

### Objective and Experimental Design

Test whether the Day 24 proportional, class-aware training selection
improves detection at the same CPU pilot image budget. This experiment
compares the historical Day 20 sorted subset with the Day 24 optimized
subset, using freshly initialized pretrained YOLO11n weights for the
Day 25 training (not a continuation of Day 20).

| Parameter | Day 20 | Day 25 |
|-----------|--------|--------|
| Training selection | First sorted fraction | Explicit Day 24 class-aware manifest |
| Original train image budget | 563 / 2,816 (19.9929%) | 563 / 2,816 (19.9929%) |
| Dataset fraction argument | 0.2 | 1.0 (entire 563-image manifest) |
| Raw annotation rows | 1,191 | 1,242 |
| Weak-class rows (dent, scratch, crack) | 828 | 1,003 |
| Starting weights | yolo11n.pt | yolo11n.pt |
| Training image size | 480px | 480px |
| Epochs / batch | 6 / 2 | 6 / 2 |
| Device / workers | CPU / 0 | CPU / 0 |
| Seed / deterministic | 42 / true | 42 / true |
| Scale / mosaic | 0.1 / 0.0 | 0.1 / 0.0 |
| AMP | False | False |
| Validation split | 810 images, 1,744 annotations | Same |
| Evaluation resolutions | 320px and 480px | 320px and 480px |

Training configuration verification found only data, fraction, name and
save_dir differences in the saved arguments. The fraction 1.0 applies
to the explicit training list, not the full original training split.
Day 24 relative manifest and loader SHA256 checks matched. Day 20
candidate manifest and class counts were reconstructed and verified.
The two subsets have different actual images and annotation composition;
equal image budget does not mean equal annotation counts or equivalent
difficulty.

### Dataset Composition

| Class | Full training annotations | Day 20 sorted | Day 25 class-aware |
|-------|--------------------------:|--------------:|-------------------:|
| Dent | 1,806 | 336 | 361 |
| Scratch | 2,560 | 383 | 512 |
| Crack | 651 | 109 | 130 |
| Glass shatter | 475 | 143 | 95 |
| Lamp broken | 494 | 120 | 99 |
| Tire flat | 225 | 100 | 45 |
| Total | 6,211 | 1,191 | 1,242 |

Weak-class coverage rose from 16.50% to 19.99%; other-class coverage
fell from 30.40% to 20.02%. These are raw training annotation
coverage measures, not detection accuracy or augmented target counts.

### Training Completion and Evaluation Protocol

Day 25 completed all six epochs on CPU. Both best.pt and last.pt exist.
The training results.csv recorded 2,489.01 seconds at epoch six
(approximately 41 minutes 29 seconds). Its final logged precision,
recall, mAP50 and mAP50-95 were 60.563%, 42.881%, 42.172% and
31.568%, respectively. These are epoch logs, separate from the
separate best-checkpoint validation results below.

Final Day 25 training losses (box, classification, DFL):
1.43133, 2.17237, 1.54904. Final validation losses:
1.56520, 2.33887, 1.63096. Declining loss does not establish
the absence of overfitting over six epochs.

The comparison verified checkpoint SHA256 hashes, six completed epochs,
manifest identity, current validation paths/label hash, and historical
Day 20 evaluation settings. Both best checkpoints were evaluated twice
on the same original validation split with:

- split=val, device=cpu, batch=2, workers=0
- conf=0.001, iou=0.70 (NMS), max_det=300, rect=True
- augment=False, plots=False, save_json=False, verbose=False, exist_ok=False

The reported precision and recall are Ultralytics validation metrics,
not fixed-confidence pooled matching diagnostics. NMS IoU is distinct
from the IoU thresholds used for AP. Weak-class mean AP50-95 is the
unweighted mean of dent, scratch and crack AP50-95.

### Controlled Checkpoint Results

| Checkpoint / evaluation size | Precision (%) | Recall (%) | mAP50 (%) | mAP50-95 (%) | Weak mean AP50-95 (%) | Inference (ms/image) |
|------------------------------|--------------:|-----------:|----------:|-------------:|----------------------:|---------------------:|
| Day 20 / 320px | 49.92 | 40.71 | 39.68 | 30.01 | 4.2210 | 51.89 |
| Day 20 / 480px | 44.58 | 42.77 | 43.62 | 34.05 | 5.1501 | 71.01 |
| Day 25 / 320px | 47.75 | 40.41 | 38.94 | 28.46 | 4.5152 | 43.06 |
| Day 25 / 480px | 60.51 | 42.65 | 42.27 | 31.59 | 5.9339 | 71.84 |

All 58 historical Day 20 baseline checks matched; the maximum
reported metric delta was 0.000000 pp. Inference time is the CPU
forward-pass timing reported by Ultralytics, excluding preprocessing
and postprocessing. These single-run measurements do not establish
an end-to-end speed improvement.

### Same-Resolution AP Comparison

All values below are AP50-95 percentages (overall mAP across six
classes or unweighted mean for weak classes); differences are
percentage points (pp) computed from the underlying unrounded values.

| Metric | D20 / 320 | D25 / 320 | Delta (pp) | D20 / 480 | D25 / 480 | Delta (pp) |
|--------|----------:|----------:|-----------:|----------:|----------:|-----------:|
| Overall mAP50-95 | 30.0148 | 28.4562 | -1.5587 | 34.0500 | 31.5857 | -2.4643 |
| Weak-class mean AP | 4.2210 | 4.5152 | +0.2942 | 5.1501 | 5.9339 | +0.7838 |
| Dent | 5.9682 | 7.1054 | +1.1371 | 5.4157 | 8.4237 | +3.0080 |
| Scratch | 5.8109 | 5.4877 | -0.3231 | 8.8386 | 8.8000 | -0.0386 |
| Crack | 0.8839 | 0.9526 | +0.0687 | 1.1959 | 0.5779 | -0.6180 |
| Glass shatter | 71.2626 | 67.8506 | -3.4120 | 79.5585 | 72.5655 | -6.9929 |
| Lamp broken | 27.8226 | 26.6766 | -1.1460 | 35.1829 | 30.9280 | -4.2549 |
| Tire flat | 68.3406 | 62.6641 | -5.6765 | 74.1084 | 68.2188 | -5.8896 |

| Other validation metric | Delta at 320px (pp) | Delta at 480px (pp) |
|-------------------------|--------------------:|--------------------:|
| Precision | -2.1754 | +15.9282 |
| Recall | -0.2992 | -0.1212 |
| mAP50 | -0.7438 | -1.3516 |

### Reproducibility and Generated Artifacts

From the repository root with the existing virtual environment active:

```powershell
python scripts/train_class_aware_model.py --dry-run
python scripts/train_class_aware_model.py
python scripts/compare_class_aware_training.py --dry-run
python scripts/compare_class_aware_training.py
python scripts/visualize_class_aware_training.py --dry-run
python scripts/visualize_class_aware_training.py
```

Run training only when a new run is intended; the training script
protects the existing run directory. The comparison can create a
suffixed output directory on repeat runs. The visualizer reads
completed comparison reports and the two training logs without new
inference or training. Dry runs perform checks without running the
corresponding training, evaluation or chart generation.

```text
data/processed/training/cpu_pilot_480_20pct_6epochs_scale01_class_aware/
    args.yaml
    results.csv
    day25_experiment_settings.json
    weights/
        best.pt
        last.pt
data/processed/evaluation/day25_class_aware_training/
    checkpoint_class_aware_comparison.csv
    checkpoint_per_class_comparison.csv
    class_aware_training_effect.csv
    historical_baseline_check.csv
    experiment_settings.json
    validation_runs/
    charts/
        overall_metric_comparison.png
        per_class_ap_comparison.png
        weak_class_ap_comparison.png
        class_aware_training_effect.png
        inference_time_comparison.png
        epoch_metric_comparison.png
        training_validation_loss.png
```

The visualization preflight verified 4 overall, 24 class, 22 effect,
58 historical-check and 12 epoch rows. Seven charts were subsequently
available for review. Generated dataset files, weights and reports
remain local, not committed to Git.

### Interpretation and Decision

- At 480px, Day 25 precision improved by 15.9282 pp, while recall
  was nearly unchanged. This is not evidence of improved precision
  at a fixed deployment confidence.
- Weak-class mean AP improved at both evaluation sizes, driven
  principally by dent AP. Scratch AP was almost unchanged at 480px.
- Crack AP decreased at 480px and remained under 1% for Day 25 at
  both sizes. Crack detection remains unresolved.
- Overall mAP50-95 decreased at both sizes. All three previously
  stronger classes lost AP at both resolutions.
- Day 20 / 480px remains the best overall validation mAP50-95
  checkpoint (34.05%). Day 25 / 480px has the best weak-class mean
  AP50-95 in this comparison (5.9339%) and is retained separately.
- One training run per subset cannot establish a robust causal
  effect or generalization. Data composition and training difficulty
  differ, label semantics remain unverified, and neither checkpoint is
  reliable for autonomous inspection.
- Recommended next experiment: controlled fixed-confidence diagnostics
  for Day 20 versus Day 25 at common resolutions and matching settings,
  including pooled F1, weak-class recall, crack errors and size strata.
  Preserve the independent test split until final evaluation.

---

## Day 26 - Controlled Class-Aware Confidence and Failure Comparison

### Objective and Controlled Evaluation

Day 26 compared the Day 20 sorted-subset checkpoint and the Day 25
class-aware checkpoint at 320px and 480px on the same 810 validation
images and 1,744 annotations. No retraining was performed. At confidence
0.25, pooled weak-class recall rose from 9.18% to 12.16% at 320px and
14.15% to 16.29% at 480px. Improvements in dent and scratch recall did
not resolve crack detection; Day 25 matched zero cracks at 0.20 and
0.25 at either resolution. Pooled F1 at 480px and confidence 0.25
fell from 33.48% to 33.03%. Day 20 / 480px / confidence 0.20 remains
the best tested pooled-F1 operating point (33.60%), while Day 25
at the same setting reached 33.33% F1 and 18.92% weak-class recall.
These are validation diagnostics, not mAP scores or deployment guarantees.

Both models were trained at 480px for six CPU epochs on 563
unique training images, using different training subsets (Day 20
sorted, Day 25 class-aware). Day 26 reuses their saved best.pt
checkpoints; there is no training, checkpoint modification, dataset
change or test evaluation.

| Parameter | Setting |
|-----------|---------|
| Validation images / annotations | 810 / 1,744 |
| Weak classes / corresponding annotations | Dent, scratch, crack / 1,406 |
| Crack annotations | 177 |
| Checkpoints | Day 20 and Day 25 |
| Evaluation sizes | 320px and 480px |
| Device | CPU |
| Inference confidence | 0.01 |
| Tested confidence settings | 0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90 |
| Detailed thresholds | 0.01, 0.05, 0.10, 0.20, 0.25 |
| Fixed comparison confidence | 0.25 |
| NMS IoU / match IoU / lower diagnostic IoU | 0.70 / 0.50 / 0.10 |
| Maximum retained predictions per image | 300 |

Each case performs inference at confidence 0.01, then filters retained
post-NMS predictions at higher thresholds (confidence > threshold)
and reuses the Day 14 diagnostic matcher. A true positive requires a
correct class and a one-to-one match at the matching IoU threshold.
Pooled precision = TP/(TP+FP), pooled recall = TP/(TP+FN), pooled
F1 = 2TP/(2TP+FP+FN), and weak-class recall = correctly matched
dent/scratch/crack annotations divided by 1,406. These are not the
Ultralytics precision/recall or AP/mAP values from Day 25.

### Fixed-Confidence Results (0.25)

| Checkpoint / size | TP | FP | FN | Precision (%) | Recall (%) | F1 (%) | Weak-class recall (%) |
|-------------------|---:|---:|---:|--------------:|-----------:|-------:|----------------------:|
| Day 20 / 320px | 336 | 334 | 1,408 | 50.15 | 19.27 | 27.84 | 9.18 |
| Day 25 / 320px | 354 | 421 | 1,390 | 45.68 | 20.30 | 28.11 | 12.16 |
| Day 20 / 480px | 467 | 579 | 1,277 | 44.65 | 26.78 | 33.48 | 14.15 |
| Day 25 / 480px | 458 | 571 | 1,286 | 44.51 | 26.26 | 33.03 | 16.29 |

| Metric | Change at 320px (pp) | Change at 480px (pp) |
|--------|---------------------:|---------------------:|
| Pooled precision | -4.47 | -0.14 |
| Pooled recall | +1.03 | -0.52 |
| Pooled F1 | +0.27 | -0.44 |
| Pooled weak-class recall | +2.99 | +2.13 |

Changes are Day 25 minus Day 20 at the same size, using the effect
chart's rounding of underlying values; displayed rounded endpoints may
differ by 0.01 pp when subtracted. The additional 42 weak-class TP
at 320px and 30 at 480px demonstrate a shift in detection outcomes,
not a universal gain. At 480px there were nine fewer overall correct
matches despite the weak-class gains.

### Class-Wise Recall at Confidence 0.25

| Class (validation GT) | D20 / 320 | D25 / 320 | D20 / 480 | D25 / 480 |
|-----------------------|----------:|----------:|----------:|----------:|
| Dent (501) | 33 / 501 (6.59%) | 37 / 501 (7.39%) | 47 / 501 (9.38%) | 52 / 501 (10.38%) |
| Scratch (728) | 93 / 728 (12.77%) | 134 / 728 (18.41%) | 152 / 728 (20.88%) | 177 / 728 (24.31%) |
| Crack (177) | 3 / 177 (1.69%) | 0 / 177 (0.00%) | 0 / 177 (0.00%) | 0 / 177 (0.00%) |
| Glass shatter (135) | 96 / 135 (71.11%) | 97 / 135 (71.85%) | 128 / 135 (94.81%) | 118 / 135 (87.41%) |
| Lamp broken (141) | 75 / 141 (53.19%) | 42 / 141 (29.79%) | 88 / 141 (62.41%) | 58 / 141 (41.13%) |
| Tire flat (62) | 36 / 62 (58.06%) | 44 / 62 (70.97%) | 52 / 62 (83.87%) | 53 / 62 (85.48%) |
| Pooled weak classes (1,406) | 129 (9.18%) | 171 (12.16%) | 199 (14.15%) | 229 (16.29%) |

At 480px, dent gained five correct matches and scratch gained 25.
Lamp broken lost 30 and glass shatter lost ten, while tire flat gained
one. The strong-class declines help explain the pooled performance trade-off.

### Diagnostic Error Events at Confidence 0.25

| Event | D20 / 320 | D25 / 320 | D20 / 480 | D25 / 480 |
|-------|----------:|----------:|----------:|----------:|
| Classification error | 39 | 55 | 56 | 80 |
| Localization error | 62 | 124 | 87 | 100 |
| Classification and localization error | 47 | 63 | 65 | 80 |
| Extra overlapping prediction | 32 | 46 | 89 | 102 |
| Unmatched prediction | 154 | 133 | 282 | 209 |
| Missed ground truth (unpaired) | 1,260 | 1,148 | 1,069 | 1,026 |

Paired classification/localization errors contribute one FP and one
FN each. Unpaired missed-ground-truth events are only a subset of
false negatives. At 480px unpaired misses fell by 43, yet paired
errors increased by 52, so total false negatives increased by nine.
At 320px, additional TP came with 87 additional false positives.

### Best Tested Pooled-F1 Operating Points

| Checkpoint / size | Confidence | Pooled F1 (%) | Weak-class recall (%) |
|-------------------|-----------:|--------------:|----------------------:|
| Day 20 / 320px | 0.15 | 29.57 | 13.09 |
| Day 25 / 320px | 0.15 | 29.25 | 16.29 |
| Day 20 / 480px | 0.20 | 33.60 | 17.14 |
| Day 25 / 480px | 0.20 | 33.33 | 18.92 |

The maximizing tested threshold is unchanged at each resolution.
This is the best pooled F1 among 12 discrete validation settings,
not an optimized continuous threshold, class-specific threshold,
AP curve, or independent deployment guarantee.

### Crack Confidence Trade-Off and Paired Transitions

Correct matches among 177 crack annotations per case:

| Confidence | D20 / 320 TP | D25 / 320 TP | D20 / 480 TP | D25 / 480 TP |
|------------|-------------:|-------------:|-------------:|-------------:|
| 0.01 | 30 | 24 | 30 | 28 |
| 0.05 | 9 | 7 | 9 | 2 |
| 0.10 | 4 | 2 | 4 | 1 |
| 0.20 | 3 | 0 | 0 | 0 |
| 0.25 | 3 | 0 | 0 | 0 |

At 0.01, Day 25 correctly matched 24/177 cracks at 320px (13.56%)
and 28/177 at 480px (15.82%), compared with 30/177 (16.95%) each
for Day 20. The false-positive curves show substantial reductions
in incorrect crack predictions at the minimum confidence, but
also fewer correct matches; this is not reliable crack recovery.

Paired crack outcomes at confidence 0.01:

| Evaluation size | Both matched | Day 20 only | Day 25 only | Neither matched | Net TP change |
|-----------------|-------------:|------------:|------------:|----------------:|--------------:|
| 320px | 13 | 17 | 11 | 136 | -6 |
| 480px | 12 | 18 | 16 | 131 | -2 |

A Day 25-only match is a recovered case relative to Day 20, while
a Day 20-only match is a lost match at the same threshold. This is
a comparison of the same annotated objects. At confidence 0.25,
three cracks were matched only by Day 20 at 320px and none by Day 25;
at 480px neither model matched any of the 177. A low false-positive
count with zero TP is not detection success.

### Weak-Class Geometry Recall at Confidence 0.25

| Geometry / class | GT count | D20 / 320 TP | D25 / 320 TP | D20 / 480 TP | D25 / 480 TP |
|------------------|---------:|-------------:|-------------:|-------------:|-------------:|
| Small dent | 26 | 0 | 0 | 0 | 0 |
| Small scratch | 32 | 0 | 0 | 1 | 0 |
| Small crack | 75 | 1 | 0 | 0 | 0 |
| Thin dent | 10 | 0 | 0 | 0 | 0 |
| Thin scratch | 19 | 0 | 0 | 0 | 0 |
| Thin crack | 55 | 1 | 0 | 0 | 0 |

All geometry uses a nominal 480px projection regardless of evaluation
size, with small = projected area < 1,024 px², thin = projected shorter
side < 16 px. The bins can overlap and do not measure physical
damage size or severity. Day 25 matched none of the 133 small or
84 thin weak-class annotations at either resolution. The sample
counts are different by class; neither this comparison nor the
preceding class-aware training establishes the cause of these failures.

### Verification and Reproducibility

The comparison preflight checks the Day 25 checkpoint SHA256 identities,
validation paths and label hash, class mapping, and Day 21 settings;
the full run verifies that checkpoint and validation identities do not
change during evaluation. The visualizer checks 48 overall, 288 class,
336 error, 34,880 per-annotation, 800 geometry, 40 paired weak-class,
1,770 crack-transition and 840 historical count-check rows. All twelve
charts were supplied for review. The review uses values printed on the
charts (rounded where shown) and counts derived from those values.
The Day 20 fixed-confidence counts shown agree with Day 21; the charts
display no historical mismatch warning. The full 840-check status should
be confirmed from the terminal or historical_baseline_check.csv before
asserting exact reproduction of every historical count.

```powershell
python scripts/compare_class_aware_confidence.py --dry-run
python scripts/compare_class_aware_confidence.py
python scripts/visualize_class_aware_confidence.py --dry-run
python scripts/visualize_class_aware_confidence.py
```

Dry runs verify inputs/reports without inference or chart creation,
respectively. The comparison reads the earlier Day 21 and Day 25
reports; use --day21-dir and --day25-dir if those runs have suffixed
paths. Repeated comparison runs use a new suffixed directory, and
the visualizer selects the latest completed full run by default.
Use --run-dir to select a specific completed report. No additional
training is needed to generate charts.

```text
data/processed/evaluation/
    day26_class_aware_confidence/
        checkpoint_threshold_comparison.csv
        per_class_threshold_comparison.csv
        error_type_comparison.csv
        fixed_threshold_comparison.csv
        fixed_threshold_effect.csv
        best_operating_points.csv
        ground_truth_details.csv
        size_stratified_recall.csv
        paired_weak_class_summary.csv
        crack_paired_transitions.csv
        historical_baseline_check.csv
        experiment_settings.json
        crack_examples/
        charts/
            confidence_threshold_metrics.png
            precision_recall_operating_points.png
            fixed_threshold_metrics.png
            fixed_threshold_detection_counts.png
            fixed_threshold_class_recall.png
            fixed_threshold_error_distribution.png
            best_operating_points.png
            fixed_threshold_effect.png
            weak_class_confidence_recall.png
            crack_confidence_tradeoff.png
            crack_paired_transitions.png
            weak_class_geometry_recall.png
```

Keep reports, example images, dataset and checkpoints local.

### Interpretation and Next Experiment

- Retain both checkpoints and investigate crack labels and visual
  appearance, confusion with scratch, and paired localization failures.
  A proposed next step is a training-only qualitative annotation audit
  and review of the existing validation error examples; do not change
  labels without evidence or use the reserved test set for tuning.
- Consider crack-focused sampling, resolution, and training duration as
  controlled follow-up experiments after identifying actionable issues.
  Retain common validation protocols and compare strong-class trade-offs.
- Neither checkpoint is ready for autonomous vehicle inspection.
  Preserve the independent test split for final evaluation.

---

## Day 27 - Training Crack Annotation Quality Audit and Visualization

### Objective and Scope

Day 26 showed that improved weak-class representation and recall did not
resolve crack detection. At fixed confidence 0.20 and 0.25, the Day 25
class-aware checkpoint correctly matched zero validation cracks at either
320px or 480px. Day 27 therefore investigated the training annotations,
rather than changing confidence thresholds or training another checkpoint.

The read-only audit used the original training split: 2,816 images and
6,211 annotation rows, including 434 images containing 651 crack boxes
(YOLO class 2). It compared the reconstructed Day 20 sorted-path candidate
subset and the verified Day 24 class-aware manifest (used for the Day 25
training run), each containing 563 unique training images. The same image
budget is 19.99% of the full training split. No validation or test images
were audited on Day 27; no inference, retraining, label correction, split
change or new subset was performed.

### Geometry and Audit Method

- Verified the existing dataset configuration, loader path order, label
  association, training class totals, and both subset manifest hashes.
- Calculated crack bounding-box width and height using nominal
  aspect-preserving projection to 480px:
  `gain = min(480 / image_width, 480 / image_height)`.
- Small means projected area strictly below 1,024 px²; thin means the
  projected shorter side is strictly below 16 px.
- Each crack belongs to exactly one of four geometry strata. "Neither"
  means neither threshold is met, not that the damage is easy to detect.
- Checked exact duplicate labels, boxes beyond image bounds, proximity
  to an image edge, pairwise overlap and EXIF orientation.
- IoU is intersection divided by union. Containment is the intersection
  divided by the smaller of the two box areas. Same-class and other-class
  overlap maxima are recorded separately.
- Counted other damage classes in crack-containing images. One image may
  contain several classes.
- Geometry is based on original boxes projected to a nominal input size,
  not the physically damaged area or empirical augmented training targets.

### Geometry Distribution and Same-Budget Coverage

| Exclusive geometry stratum | Full train | Share of crack boxes | Day 20 count | Day 20 coverage | Day 24 count | Day 24 coverage |
|---|---:|---:|---:|---:|---:|---:|
| Small and thin | 175 | 26.88% | 30 | 17.14% | 35 | 20.00% |
| Small only | 84 | 12.90% | 14 | 16.67% | 17 | 20.24% |
| Thin only | 9 | 1.38% | 3 | 33.33% | 2 | 22.22% |
| Neither | 383 | 58.83% | 62 | 16.19% | 76 | 19.84% |
| Total | 651 | 100.00% | 109 | 16.74% | 130 | 19.97% |

Small annotations total 259 / 651 (39.78%); thin annotations total
184 / 651 (28.26%). Their union is 268 / 651 (41.17%), not their sum.

| Metric | Full train | Day 20 sorted | Day 24 class-aware | Change (Day 24 minus Day 20) |
|---|---:|---:|---:|---:|
| Unique training images | 2816 | 563 | 563 | 0 |
| Crack-containing images | 434 | 75 (17.28%) | 86 (19.82%) | +11 (+2.53 pp) |
| Crack annotations | 651 | 109 (16.74%) | 130 (19.97%) | +21 (+3.23 pp) |

The image and annotation coverage denominators are 434 and 651,
respectively. The Day 24 manifest contains 19.27% more crack boxes than
the Day 20 reconstructed candidate subset (21 / 109), with no increase
in image budget. Coverage of the small-and-thin, small-only and neither
strata increased. Thin-only coverage decreased from 3/9 to 2/9; the small
denominator makes this percentage sensitive to single annotations.
Near-proportional representation is not equivalent to model recall.

### Geometric and Overlap Indicators

| Indicator | Flagged crack annotations | Share of 651 |
|---|---:|---:|
| Exact duplicate box | 0 | 0.00% |
| Out-of-bounds box | 0 | 0.00% |
| Near image edge (distance <= 2 projected px) | 67 | 10.29% |
| Same-class IoU >= 0.50 | 0 | 0.00% |
| Other-class IoU >= 0.50 | 3 | 0.46% |
| Same-class containment >= 0.80 | 22 | 3.38% |
| Other-class containment >= 0.80 | 112 | 17.20% |
| Nonstandard EXIF orientation | 0 | 0.00% |

The 112 other-class containment flags are the most frequent indicator.
Zero duplicate-box and out-of-bounds flags were reported among the crack
boxes. Flags can overlap, so the rows must not be summed as a count of
unique flagged annotations. A contained, edge-adjacent or overlapping
annotation may be valid. No geometric indicator alone confirms an error.

### Co-occurrence with Other Damage Classes

| Other damage class | Images containing both classes | Share of 434 crack images |
|---|---:|---:|
| Dent | 250 | 57.60% |
| Scratch | 262 | 60.37% |
| Glass shatter | 11 | 2.53% |
| Lamp broken | 162 | 37.33% |
| Tire flat | 16 | 3.69% |

Scratch and dent are the most common co-occurring categories. Their
presence motivates reviewing class boundaries, but image-level
co-occurrence is not proof of model confusion or incorrect labeling.
The percentages are nonexclusive.

### Stratified Visual Review

Used random seed 42 to select up to 12 crack annotations from each
exclusive geometry stratum, then fill the shortfall to 48 from the
remaining annotations. The thin-only stratum had only nine boxes;
all nine were selected, and three extra "neither" annotations filled
the shortfall. The 48 review panels (R001-R048) correspond to 47 unique
images. Each panel shows the target annotation in teal, other boxes
in orange and an unmarked context crop.

The blank review template retained the original filename, one-based
annotation row index, stratum, subset membership and indicator list.
The separate completed review CSV contains AI-assisted provisional
review judgments and notes. It is not independently human-verified
ground truth, and no reviewed label has been changed.

| Review status (CSV key) | Count | Share of 48 |
|---|---:|---:|
| Visually acceptable (`correct`) | 34 | 70.83% |
| Ambiguous class (`ambiguous_class`) | 8 | 16.67% |
| Wrong class (`wrong_class`) | 0 | 0.00% |
| Loose box (`loose_box`) | 2 | 4.17% |
| Incomplete box (`incomplete_box`) | 1 | 2.08% |
| Unclear damage (`unclear_damage`) | 1 | 2.08% |
| Other (`other`) | 0 | 0.00% |
| Uncertain (`uncertain`) | 2 | 4.17% |

34 of 48 (70.83%) were provisionally visually acceptable; 14 of 48
(29.17%) require further inspection. No sample received the provisional
wrong-class status. That does not establish the absence of wrong-class
labels. Ambiguous class was the most frequent non-correct status (8).

| Geometry stratum | Reviewed annotations | Visually acceptable | Needs further inspection | Share needing inspection |
|---|---:|---:|---:|---:|
| Small and thin | 12 | 7 | 5 | 41.67% |
| Small only | 12 | 8 | 4 | 33.33% |
| Thin only | 9 | 7 | 2 | 22.22% |
| Neither | 15 | 12 | 3 | 20.00% |
| Total | 48 | 34 | 14 | 29.17% |

The small-and-thin group had the highest observed share needing
inspection (5/12 = 41.67%) in this sample. The strata were deliberately
sampled at unequal fractions of their full-training denominators;
the pooled percentages are descriptive, not estimates of population
annotation error prevalence.

### Automated Indicators Compared with Visual Judgment

| Automated indicator presence | Reviewed | Visually acceptable | Needs further inspection | Share needing inspection |
|---|---:|---:|---:|---:|
| No indicator | 32 | 25 | 7 | 21.88% |
| One or more indicators | 16 | 9 | 7 | 43.75% |

Within the reviewed sample, 7 of 16 flagged boxes and 7 of 32 unflagged
boxes need further inspection. Indicators may help prioritize review
but do not reliably separate semantic issues from acceptable boxes.
In particular, absence of an indicator does not guarantee a valid
annotation. Neither these counts nor the provisional reviewer statuses
establish precision or recall for an error detector.

### Verification and Reproducibility

The following SHA256 digests identify the audited inputs:

| Item | SHA256 |
|---|---|
| Day 20 reconstructed ordered relative-image manifest | `0845a158acb7d68512aabacb2b51c4a6874ccfa8ae18a87ecd56342ef0b2a2db` |
| Day 24 ordered selected relative-image manifest | `3966c5ec40d51d4111867e2a62b8056a89047462a15dad5f37249f500ae447f6` |
| Original training label digest | `70f645b3979ee6a6157bf9fca9c4def65b9f4893a36232a6cbfca7859d65dae8` |

Manifest digests are SHA256 over newline-joined relative image paths
in their recorded order; the training-label digest is built in loader
order from each relative image name, a null separator and the SHA256
digest of its corresponding label bytes. The Day 20 manifest is a
reconstruction verified against the Day 23 audit, not an independently
saved historical list of effective augmented targets.

The audit creates 651 annotation-detail rows, 434 image-summary rows,
12 geometry summary rows, 24 indicator summary rows, 15 co-occurrence
rows and 48 review-template rows. The chart script validates recorded
settings, summary reconciliation, expected counts and seeded review
identities, including immutable review metadata and all completed
statuses/notes. It reads the stored digests; it does not rehash the
underlying dataset. The original settings record is an audit-time
snapshot (manual review pending at that moment); the separately
completed review CSV and generated charts document subsequent review
completion. The nine supplied charts were generated and inspected;
their displayed aggregate counts agree with the audit and review.
The reference line crosses a few value labels in the subset coverage
charts; this is cosmetic and does not affect the data.

### Generated Reports and Charts

```text
data/processed/evaluation/
    day27_crack_annotation_audit/
        crack_annotation_details.csv
        crack_image_summary.csv
        crack_geometry_summary.csv
        crack_quality_indicators.csv
        crack_cooccurrence.csv
        experiment_settings.json
        review_template.csv
        review_completed.csv
        review_images/
            R001.jpg ... R048.jpg
        charts/
            crack_geometry_distribution.png
            crack_subset_coverage.png
            crack_geometry_subset_coverage.png
            crack_projected_geometry_scatter.png
            crack_quality_indicators.png
            crack_class_cooccurrence.png
            crack_visual_review_status.png
            crack_visual_review_by_geometry.png
            crack_indicators_vs_visual_review.png
```

Keep the reports, review panels, labels, datasets and checkpoints local,
subject to the original CarDD licensing terms. The project does not need
to commit the raw images or generated artifacts to reproduce the workflow.

### Reproduction Commands

```powershell
python scripts/audit_crack_annotations.py --dry-run
python scripts/audit_crack_annotations.py
# Save the completed review into the existing audit output directory.
python scripts/visualize_crack_annotation_audit.py --dry-run
python scripts/visualize_crack_annotation_audit.py
```

Run from the project root with the project's Python virtual environment
activated. The audit script uses the existing Day 23 dataset-audit helpers,
the original YOLO training dataset and the Day 24 relative-image manifest.
It requires the existing Pillow, PyYAML and Ultralytics environment.
The visualizer uses Matplotlib and NumPy. Dry runs validate inputs without
generating output files. Preserve the original audit directory and existing
charts before any rerun; the scripts refuse to overwrite their output.
The AI-assisted review decisions must be supplied separately; the audit
creates a blank template and does not assign semantic review statuses.

### Interpretation and Next Experiment

- Small or thin geometry, visually ambiguous classes and overlapping
  annotations are actionable hypotheses, not established causes of low
  crack AP or recall.
- Revisit the 14 review samples needing further inspection using the original
  images and a consistent class/bounding-box rubric. Obtain independent
  human confirmation before changing any label, especially ambiguous
  cracks versus scratches, ruptures, missing material and paint damage.
- If corrections are justified, record them separately in a versioned
  training-only label copy with source IDs, reviewer decisions and an
  audit trail. Do not overwrite the original dataset or change the
  validation/test annotations for tuning.
- Compare controlled crack-focused sampling, input resolution or training
  duration against unchanged Day 20 and Day 25 checkpoints; isolate one
  experimental factor as far as practical, evaluate on the original
  validation split and monitor all six classes. Validate improvements
  across more than one run when resources allow.
- Day 27 is an annotation-analysis milestone, not a model-performance
  result. Day 20 remains the best tested overall validation mAP50-95
  candidate (34.05% at 480px), and Day 25 remains a separate weak-class
  candidate (5.9339% weak-class mean AP50-95 at 480px). No new AP, recall,
  F1 or independent test results were produced.

---

## Day 28 - Targeted AI-Assisted Crack Annotation Review and Statistical Analysis

### Objective and Scope

Day 28 focused on targeted annotation review, packet validation,
decision comparison and statistical visualization following the training
crack audit. This step investigates annotation uncertainty as one of
several possible contributors to unresolved crack detection failures.
It did not train a model, execute new inference or set a new operating
threshold.

### Review Selection and Workflow

Day 28 followed up the Day 27 provisional stratified review of 48
crack annotations in 47 original training images. It did not create a
new training subset or independently sample the entire CarDD dataset.

- Reviewed all 14 Day 27 cases identified for further inspection
  (priority group).
- Selected six previously visually acceptable comparison cases using
  seed 28 and geometry-stratum quotas of 2 small-and-thin, 2 small-only,
  1 thin-only and 1 neither. Selection excluded already used images.
- Shuffled the 20 cases and assigned verification IDs V001-V020.
  The packet contains 20 distinct annotations in 20 distinct images.
- Prepared a local browser interface with an original-image link,
  target box overlay, optional other boxes, zoom, five decision options,
  evidence notes, progress tracking and JSON export. The prior Day 27
  status and group were withheld from the review page.
- Recorded the completed decisions with AI-assisted recommendations
  based on the Day 27 rendered review panels and exported them through
  the interface. This is an AI-assisted follow-up, not independent
  human verification, a blinded independent study or expert ground truth.
- Verified all 20 decision IDs and nonempty evidence notes, the matching
  packet ID and the source selection before producing the analysis.

Review IDs and annotation indices refer to the original training labels
(YOLO crack class 2). The five review categories are advisory judgments,
not new YOLO class IDs.

### Day 28 Decision Outcomes

| Decision | Cases | Share of 20 |
|----------|------:|------------:|
| Accept existing crack annotation | 7 | 35.0% |
| Bounding box needs review | 2 | 10.0% |
| Damage class needs review | 7 | 35.0% |
| Both class and box need review | 1 | 5.0% |
| Unclear / needs expert review | 3 | 15.0% |
| **Total** | **20** | **100.0%** |

Seven annotations were provisionally accepted and 13 require further
inspection. The 65% further-inspection share is a descriptive result of
this deliberately enriched sample, not a confirmed annotation error rate.

### Selection Group and Geometry Breakdown

| Selection group | Reviewed | Accepted | Further review |
|-----------------|---------:|---------:|---------------:|
| Priority (previously flagged) | 14 | 2 | 12 |
| Comparison (previously acceptable) | 6 | 5 | 1 |
| **Total** | **20** | **7** | **13** |

| Nominal 480px geometry | Reviewed | Accepted | Further review |
|------------------------|---------:|---------:|---------------:|
| Small and thin | 7 | 3 | 4 |
| Small only | 6 | 2 | 4 |
| Thin only | 3 | 1 | 2 |
| Neither | 4 | 1 | 3 |
| **Total** | **20** | **7** | **13** |

The geometry definitions are the same as Day 27: small projected box
area below 1,024 px²; thin projected shorter side below 16 px. The four
strata are mutually exclusive and describe projected boxes, not physical
damage dimensions or severity. Their small, unequal, selected denominators
do not support generalizing review rates to all training annotations.

### Day 27 vs. Day 28 Decision Agreement

For a matched comparison, the original Day 27 status vocabulary was
explicitly harmonized to the Day 28 five-category rubric:

| Day 27 original status | Day 28 comparable category |
|------------------------|----------------------------|
| correct | accept |
| loose_box, incomplete_box | box_needs_review |
| ambiguous_class, wrong_class | class_needs_review |
| unclear_damage, uncertain, other | unclear |
| No direct Day 27 equivalent | both_need_review |

For the binary comparison, accept stays accept; all other categories
are grouped as further review. Rows are Day 27 assignments, columns
are Day 28 decisions, for exactly the same 20 cases.

| Day 27 / Day 28 | Accept | Further review | Total |
|-----------------|-------:|---------------:|------:|
| Accept | 5 | 1 | 6 |
| Further review | 2 | 12 | 14 |
| **Total** | **7** | **13** | **20** |

Binary accept/further-review agreement is (5 + 12) / 20 = **85.0%**.
Five-category harmonized agreement is (5 + 2 + 7 + 0 + 2) / 20 =
**80.0%**.

| Day 27 mapped / Day 28 | Accept | Box review | Class review | Both review | Unclear |
|------------------------|-------:|-----------:|-------------:|------------:|--------:|
| Accept | 5 | 0 | 0 | 1 | 0 |
| Box review | 1 | 2 | 0 | 0 | 0 |
| Class review | 0 | 0 | 7 | 0 | 1 |
| Both review | 0 | 0 | 0 | 0 | 0 |
| Unclear | 1 | 0 | 0 | 0 | 2 |

Neither agreement percentage measures detection accuracy, annotation
correctness or independent inter-rater reliability. The review phases
reuse the same source annotations and AI-assisted methodology; the
harmonized comparison is not exact agreement of their original
different status vocabularies.

### Changed Decisions and Advisory Review Queue

| Verification ID | Day 27 original | Day 27 mapped | Day 28 decision |
|-----------------|-----------------|---------------|-----------------|
| V009 | Uncertain | Unclear | Accept |
| V015 | Incomplete box | Box review | Accept |
| V018 | Correct | Accept | Both review |
| V019 | Ambiguous class | Class review | Unclear |

There were four harmonized changes; only V009, V015 and V018 changed
binary disposition. V019 remained a further-review case. A changed
judgment does not establish which decision is correct.

- Class rubric check: 8 candidates (7 class-only plus 1 combined).
- Bounding box extent check: 3 candidates (2 box-only plus 1 combined).
- Unclear evidence requiring expertise: 3 candidates.
- Unique further-review queue: 13 cases; the class and box counts
  overlap by one. The two categories must not be added as disjoint
  groups.

The advisory queue retains original annotation identities, the prior
and current review statuses, evidence notes and suggested follow-up
actions. No new class labels or corrected boxes were written.

### Data Integrity and Reproducibility

The local Day 28 preparation and analysis runs completed successfully.
They reconstructed the seeded queue from the Day 27 reports and
rechecked the original 2,816-image training split (6,211 annotations,
including 651 crack annotations), original training label digest
and both 563-image source subset manifests. All checks matched.
The actual analysis generated nine reports, and the visualization
stage reconciled them with the exported decisions and generated eight
charts. The visualizer used report and digest metadata rather than a
new live scan of every image.

| Setting | Value |
|---------|-------|
| Dataset split | Original training only |
| Verification selection seed | 28 |
| Ultralytics version | 8.4.251 |
| Original label digest (SHA-256) | `70f645b3979ee6a6157bf9fca9c4def65b9f4893a36232a6cbfca7859d65dae8` |
| Source Day 27 review CSV SHA-256 | `1525bdd56325c41cbb75b2a972f2eccae7d226792b363b02c0e7d3dbbc4e7bf2` |
| Review packet ID | `f239cd02444ce1e0341d017d844715ddbfaa67da24a7439ba8343b6a519bd44b` |
| Independent expert ground truth | No |
| Original labels edited by Day 28 scripts | No |
| Training or inference performed | No |
| Validation/test images accessed for Day 28 | No |

The label digest matches Day 27. This verifies the source label
identity and subset selection, but not semantic correctness of the
labels or byte-level identity of every original image; image bytes
were not fingerprinted on Day 27. Original validation and reserved
test splits remain unchanged. No model weights or thresholds were
changed.

### Generated Reports and Visualizations

Local paths relative to `data/processed/evaluation/`:

```text
    day28_crack_review_verification/
        review.html
        review_manifest.csv
        review_settings.json
        review_decisions.json
        analysis/
            analysis_report.md
            analysis_summary.json
            binary_transitions.csv
            decision_breakdown.csv
            geometry_breakdown.csv
            group_breakdown.csv
            harmonized_transitions.csv
            review_comparison.csv
            review_priority_queue.csv
        charts/
            crack_review_outcomes.png
            crack_review_by_group.png
            crack_review_by_geometry.png
            crack_binary_transitions.png
            crack_harmonized_transitions.png
            crack_review_agreement.png
            crack_expert_review_candidates.png
            crack_changed_decisions.png
```

All review exports, evidence notes, generated reports, charts and
CarDD images remain local; they are not required Git-tracked artifacts.
The tracked scripts and project documentation describe the reproducible
workflow.

### Reproduction Commands

```powershell
python scripts/prepare_crack_review_verification.py --dry-run
python scripts/prepare_crack_review_verification.py
# Open review.html, inspect the cases, and save/export all decisions.
# Save review_decisions.json beside review_manifest.csv and review_settings.json.
python scripts/analyze_crack_review_verification.py --dry-run
python scripts/analyze_crack_review_verification.py
python scripts/visualize_crack_review_verification.py --dry-run
python scripts/visualize_crack_review_verification.py
```

Run from the project root with the Python virtual environment activated.
The preparation and analysis scripts reuse the Day 23 and Day 27 audit
helpers; the visualization script uses Matplotlib and NumPy and reads
the saved review and reports rather than rescanning the images.
Preserve existing output directories before rerunning a generation
command; the scripts refuse to overwrite them. Dry runs validate data
without creating the corresponding packet, reports or charts. For an
existing completed packet, do not rerun preparation in place. Keep the
original Day 27 reports, the Day 28 manifest and exported decisions
together for reproducibility.

### Interpretation and Next Experiment

Class ambiguity is the largest specific advisory concern. Clarify
cracks versus scratches, paint/coating damage, deformation, punctures
and displaced panel seams, while recognizing that open fractures can
still be valid crack labels. Independent review is necessary for the
13 outstanding cases and useful for checking accepted cases. If changes
are eventually justified, record them with source IDs and reviewer
evidence in a separate versioned training-only label copy; keep original
CarDD labels and evaluation splits unchanged.

Plan controlled crack-focused experiments only after the rubric and
training inputs are defined. Keep the Day 20 and Day 25 baselines,
isolate the planned change, evaluate on the original validation split,
and monitor overall and all six class metrics. Do not use the reserved
test split for tuning. Day 28 produced no new AP, mAP, F1, recall,
checkpoint or model-performance gain.

---

## Day 29 - Same-Budget Crack-Focused Dataset Optimization

### Objective and motivation

The Day 25 class-aware pilot did not improve crack AP50-95 relative
to Day 20. Day 26 confirmed zero correct crack matches at confidence
0.20 and 0.25 for the Day 25 checkpoint at either evaluated resolution.
Days 27 and 28 identified annotation geometry and possible ambiguity
as research questions, not proven causes. Day 29 tests a different
training representation while preserving all original labels and
the 563-image training budget. Independent review of the 13 unresolved
Day 28 cases remains pending; their provisional judgments are not
used by the selection algorithm.

### Completed tasks

- Revalidated Day 27 / 28 audit inputs, original training labels
  and the Day 20 / 24 source manifests.
- Implemented a deterministic crack-focused whole-image swap heuristic.
- Set a 228-crack target with four exclusive geometry targets.
- Constrained noncrack class annotation coverage to 18%-22%.
- Generated and verified a 563-image training manifest and dataset YAML.
- Reconciled six CSV reports and experiment metadata.
- Generated and visually reviewed eight statistical charts.

### Same-budget subset comparison

| Metric | Day 20 sorted subset | Day 24 class-aware subset | Day 29 crack-focused subset |
|--------|----------------------|---------------------------|-----------------------------|
| Unique training images | 563 | 563 | 563 |
| Fraction of full training images | 19.99% | 19.99% | 19.99% |
| Raw annotations | 1191 | 1242 | 1340 |
| Coverage of 6211 training annotations | 19.18% | 20.00% | 21.57% |
| Crack-containing images (of 434) | 75 | 86 | 114 |
| Crack-image coverage | 17.28% | 19.82% | 26.27% |
| Crack annotations (of 651) | 109 | 130 | 228 |
| Crack annotation coverage | 16.74% | 19.97% | 35.02% |
| Small or thin crack annotations (of 268) | 47 | 54 | 103 |
| Small or thin crack coverage | 17.54% | 20.15% | 38.43% |

Day 29 adds 98 existing crack annotations relative to Day 24, a
75.38% relative increase (15.05 percentage points of original
crack annotation coverage), while all five noncrack raw class
counts remain unchanged. Small or thin crack annotations increase
from 54 to 103 (+90.74%). No extra training image slots are used.

### Crack geometry coverage at nominal 480px

| Exclusive crack geometry stratum | Full training | Day 20 | Day 24 | Day 29 target | Day 29 achieved | Day 29 coverage |
|---------------------------------|---------------|--------|--------|---------------|-----------------|-----------------|
| Small and thin | 175 | 30 | 35 | 70 | 70 | 40.00% |
| Small only | 84 | 14 | 17 | 30 | 30 | 35.71% |
| Thin only | 9 | 3 | 2 | 3 | 3 | 33.33% |
| Neither | 383 | 62 | 76 | 125 | 125 | 32.64% |
| Total | 651 | 109 | 130 | 228 | 228 | 35.02% |

Small means projected box area below 1024 square pixels; thin
means projected shorter side below 16 pixels. These are project
diagnostics, not physical damage dimensions or severity labels.
The thin-only stratum has just nine original annotations.

### Selection and integrity

| Parameter | Final result |
|-----------|--------------|
| Selection seed | 29 |
| Proposed swaps evaluated | 200000 |
| Accepted swaps | 36 |
| Initial weighted objective | 1.729889 |
| Final weighted objective | 0.000006 |
| Crack target achieved | 228 / 228 |
| Four geometry targets achieved | Yes |
| Noncrack 18%-22% coverage constraints | Satisfied |
| Day 24 crack-stratum minimum counts | Satisfied |

Objective values are rounded to six decimals as reported.
The objective measures dataset representation, not model loss, AP,
recall or accuracy. All five noncrack counts happened to match
Day 24 exactly; identical counts were not a hard equality
constraint. No new annotations were drawn or added to the source
dataset. The additional 98 raw crack annotation rows relative to
Day 24 are existing annotations on selected images.

The optimization starts from Day 24, scores each candidate with
weighted squared relative count error, and accepts feasible
strictly improving swaps. Each selected image retains every
original label. The target 228 and the geometry targets are
experimental design choices, not model-performance targets.

| Pair | First only | Shared | Second only | Union | Jaccard |
|------|------------|--------|-------------|-------|---------|
| Day 20 / Day 24 | 442 | 121 | 442 | 1005 | 12.04% |
| Day 20 / Day 29 | 444 | 119 | 444 | 1007 | 11.82% |
| Day 24 / Day 29 | 36 | 527 | 36 | 599 | 87.98% |

Jaccard is shared images divided by unique images in the pairwise
union, not by the subset size. Day 29 retains 527/563 (93.61%) of
Day 24 images and replaces 36/563 (6.39%). Both populations still
contain 563 distinct images.

| Verification | Result |
|--------------|--------|
| Full original training images / label rows | 2816 / 6211 |
| Full original training crack images / labels | 434 / 651 |
| Day 20 and Day 24 manifest identities and source split paths | Verified |
| Original training label digest | Matches Day 27 / 28 |
| Day 29 candidate relative manifest and installed loader | Verified, 563 unique original training images |
| Validation and reserved test image scanning | None |
| Original labels edited | Zero |
| Prior provisional review decisions used for selection | No |
| New training, inference or checkpoint evaluation | None |

Original training label digest (SHA-256):

```text
70f645b3979ee6a6157bf9fca9c4def65b9f4893a36232a6cbfca7859d65dae8
```

Day 29 selected relative-image manifest digest (SHA-256, LF-joined
names without terminal newline for the digest):

```text
6e76998f55e0b4829dff2e7a78d2181037280d9077da7902a84eff0917efb4c7
```

The script recomputes training label geometry and the source label
content digest, verifies the Day 20 and Day 24 relative manifests
and the Day 24 loader-file digest, then verifies the Day 29
absolute-path loader manifest using the installed image loader.
The selected loader-file hash, exact objective parameters, NumPy
and Ultralytics versions, seed, accepted swaps, actual feature counts
and target results are preserved in experiment_settings.json.
The original training label digest is not a fingerprint of all image
bytes, and validation/test image bytes were not scanned on Day 29.

### Implementation and outputs

Implemented scripts:

- scripts/create_crack_focused_subset.py
- scripts/visualize_crack_focused_subset.py

The selector audited original training data and wrote a separate
manifest, configuration and comparison reports. The visualizer
reads saved reports and does not modify source files. Eight charts
were generated and visually reviewed. The generated dataset YAML
references train_crack_focused.txt and the original validation and
reserved test paths; use fraction 1.0 for the explicit subset.

```text
data/processed/evaluation/
    day29_crack_focused_subset/
        subset_summary.csv
        class_coverage.csv
        crack_geometry_coverage.csv
        image_selection.csv
        subset_overlap.csv
        optimization_trace.csv
        experiment_settings.json
        selected_images_relative.txt
        train_crack_focused.txt
        data_crack_focused.yaml
        charts/
            class_annotation_coverage.png
            class_image_coverage.png
            crack_subset_coverage.png
            crack_geometry_coverage.png
            annotation_composition.png
            annotation_change_vs_day24.png
            optimization_objective.png
            subset_image_overlap.png
```

### Interpretation and next stage

Day 29 demonstrates that more difficult crack examples can be
represented at a fixed training image budget while preserving
noncrack raw counts. It does not establish improved YOLO detection.
Thirty-six images were replaced and raw annotation totals changed,
so the comparison cannot isolate crack count as the sole mechanism.
The original dataset and earlier checkpoints remain untouched.
Day 20 / 480px remains the best overall validation mAP50-95
checkpoint (34.05%); Day 25 / 480px remains a separate weak-class
reference. On Day 30, the plan is matched CPU retraining on the
new list and controlled validation comparison against both
checkpoints. The reserved test split remains untouched.

---

## Day 30 - Crack-Focused Model Training and Controlled Three-Checkpoint Comparison

### Controlled experiment and training budget

The Day 20 sorted subset, Day 25 class-aware subset (selected on
Day 24), and Day 30 crack-focused subset (selected on Day 29) all
contain 563 unique original training images, 19.99% of the 2816
training images. The crack-focused selection increased crack
annotations from 130 to 228 and small-or-thin crack annotations
from 54 to 103. It retains the five other raw class counts relative
to Day 25 (not necessarily their image coverage or geometry).

| Class | Day 20 sorted | Day 25 class-aware | Day 30 crack-focused | Change vs Day 25 |
|---|---|---|---|---|
| Dent | 336 | 361 | 361 | 0 |
| Scratch | 383 | 512 | 512 | 0 |
| Crack | 109 | 130 | 228 | +98 |
| Glass shatter | 143 | 95 | 95 | 0 |
| Lamp broken | 120 | 99 | 99 | 0 |
| Tire flat | 100 | 45 | 45 | 0 |
| Total | 1191 | 1242 | 1340 | +98 |

The Day 30 subset has 114 crack-containing images out of the 434
original crack-containing training images (26.27%), 228/651 crack
labels (35.02%), and 103/268 small-or-thin crack labels (38.43%).
The four exclusive projected 480px strata are 70 small-and-thin,
30 small-only, 3 thin-only and 125 neither. These are projected
bounding-box dimensions, not physical damage dimensions. All labels
are original; the Day 28 advisory review was not an exclusion or
correction filter. The actual trainer loaded the complete explicit
manifest with fraction 1.0, not an additional 20% subsample.

### Actual training settings

| Training setting | Day 30 actual |
|---|---|
| Architecture and task | YOLO11n / six-class object detection |
| Initialization | Fresh local pretrained yolo11n.pt; identity matched Day 25 |
| Training input | Verified Day 29 manifest; 563 unique training images |
| Training image size | 480px |
| Epochs completed | 6 |
| Batch | 2 |
| Device | CPU (Intel Core i7-7600U) |
| Workers | 0 |
| Seed / deterministic | 42 / True |
| Fraction | 1.0 of the explicit image list |
| Scale / mosaic | 0.1 / 0.0 |
| AMP / cache | False / False |
| Optimizer | auto; selected AdamW (lr=0.001, momentum=0.9) |
| Software | Python 3.11.9; PyTorch 2.16.0+cpu; Ultralytics 8.4.251 |
| Original validation | 810 images, 1744 annotations |
| Independent test | Not evaluated |

The Day 30 training arguments were copied from Day 25. Only data,
name and save_dir differed from Day 25; compared with Day 20 the
necessary additional difference is fraction (explicit manifest
versus sorted fraction). All unrelated saved arguments matched.
Training was performed from the same fresh pretrained weights, not
by fine-tuning the Day 25 checkpoint. Training call wall time was
2577.9 seconds (42 minutes 57.9 seconds), including the trainer
workflow; the trainer reported about 0.689 hours for six epochs.
Neither value is an inference benchmark.

### Verification

Before training, the scripts checked the actual installed dataset
loader, original training and validation label identities, earlier
subset manifests, Day 20/25 checkpoint SHA-256 hashes and six-epoch
training histories, the fresh pretrained weight identity, exact
Day 29 selected counts, and the original validation paths and label
hash. The on-train-start callback verified actual training and
validation image sets and class totals, save directory and saved
arguments before proceeding. On completion, six epochs, saved
arguments, new checkpoint hashes and protected source fingerprints
were recorded in day30_experiment_settings.json. Source and selected
label hashes were unchanged. Ultralytics created a local train.cache;
that cache is not a change to annotation text.

Day 29 relative-image manifest SHA-256:

```text
6e76998f55e0b4829dff2e7a78d2181037280d9077da7902a84eff0917efb4c7
```

Original training label digest (SHA-256):

```text
70f645b3979ee6a6157bf9fca9c4def65b9f4893a36232a6cbfca7859d65dae8
```

These refer to the ordered relative manifest and label digest,
not image-byte hashes. Original validation identity was verified;
the reserved test set was not evaluated. No old checkpoints were
overwritten. The comparison verified all three saved checkpoints,
the intended argument differences and actual validator image sets
and class counts in every run; unchanged source labels and
checkpoint hashes were rechecked after comparison. Historical metrics
matched 116/116 within 0.02 percentage points (maximum displayed
absolute difference 0.000000 pp).

### Matched validation setup

| Validation setting | Value |
|---|---|
| Data | Original data/datasets/yolo/data.yaml |
| Split | val |
| Evaluation sizes | 320 and 480px |
| Device / batch / workers | cpu / 2 / 0 |
| Prediction confidence floor | 0.001 |
| NMS IoU | 0.7 |
| max_det | 300 |
| rect / augment | True / False |
| plots / save_json / verbose / exist_ok | False / False / False / False |

All six runs use the same original 810 validation images, 1744
annotations and six classes. Confidence is the prediction floor
for AP computation, and 0.7 is the NMS setting, not the range of
IoU thresholds used for mAP50-95. The weak-class mean is the
arithmetic mean of the AP50-95 scores of dent, scratch and crack.

### Overall results (standalone matched checkpoint validation)

| Checkpoint | Evaluation size | Precision (%) | Recall (%) | mAP50 (%) | mAP50-95 (%) | Crack AP50-95 (%) | Weak-class mean AP50-95 (%) |
|---|---|---|---|---|---|---|---|
| Day 20 sorted | 320px | 49.92 | 40.71 | 39.68 | 30.0148 | 0.8839 | 4.2210 |
| Day 20 sorted | 480px | 44.58 | 42.77 | 43.62 | 34.0500 | 1.1959 | 5.1501 |
| Day 25 class-aware | 320px | 47.75 | 40.41 | 38.94 | 28.4562 | 0.9526 | 4.5152 |
| Day 25 class-aware | 480px | 60.51 | 42.65 | 42.27 | 31.5857 | 0.5779 | 5.9339 |
| Day 30 crack-focused | 320px | 45.22 | 41.46 | 41.74 | 30.0391 | 2.3005 | 5.5233 |
| Day 30 crack-focused | 480px | 44.34 | 49.76 | 45.59 | 33.7150 | 2.1853 | 6.4912 |

### Per-class AP50-95 (%)

| Damage class | Day 20 / 320 | Day 20 / 480 | Day 25 / 320 | Day 25 / 480 | Day 30 / 320 | Day 30 / 480 |
|---|---|---|---|---|---|---|
| Dent | 5.97 | 5.42 | 7.11 | 8.42 | 8.20 | 8.24 |
| Scratch | 5.81 | 8.84 | 5.49 | 8.80 | 6.07 | 9.05 |
| Crack | 0.88 | 1.20 | 0.95 | 0.58 | 2.30 | 2.19 |
| Glass shatter | 71.26 | 79.56 | 67.85 | 72.57 | 67.31 | 74.94 |
| Lamp broken | 27.82 | 35.18 | 26.68 | 30.93 | 30.12 | 38.16 |
| Tire flat | 68.34 | 74.11 | 62.66 | 68.22 | 66.24 | 69.72 |

Displayed per-class values are rounded to two decimal places.
The overall and crack-specific metrics above retain four decimals
where available.

### Same-resolution changes (percentage points)

| Day 30 minus baseline (pp) | vs Day 20 / 320 | vs Day 20 / 480 | vs Day 25 / 320 | vs Day 25 / 480 |
|---|---|---|---|---|
| Precision | -4.6983 | -0.2458 | -2.5229 | -16.1740 |
| Recall | +0.7544 | +6.9909 | +1.0537 | +7.1122 |
| mAP50 | +2.0540 | +1.9728 | +2.7977 | +3.3244 |
| mAP50-95 | +0.0243 | -0.3350 | +1.5830 | +2.1293 |
| Weak-class mean AP | +1.3023 | +1.3411 | +1.0081 | +0.5573 |
| Dent AP | +2.2276 | +2.8259 | +1.0905 | -0.1822 |
| Scratch AP | +0.2628 | +0.2080 | +0.5859 | +0.2466 |
| Crack AP | +1.4166 | +0.9894 | +1.3480 | +1.6074 |
| Glass shatter AP | -3.9509 | -4.6231 | -0.5389 | +2.3699 |
| Lamp broken AP | +2.2937 | +2.9745 | +3.4397 | +7.2294 |
| Tire flat AP | -2.1039 | -4.3846 | +3.5726 | +1.5050 |

Changes use the unrounded metrics in the saved comparison reports;
small differences from subtraction of rounded display values are
expected. Positive values mean higher measured metrics, not statistical
significance. AP/mAP are not classification accuracy, and the
Ultralytics validation precision and recall are not the pooled
fixed-confidence detection diagnostics of Days 19, 21, 22 or 26.

### CPU forward-pass time

| Checkpoint | 320px (ms/image) | 480px (ms/image) |
|---|---|---|
| Day 20 | 45.75 | 71.51 |
| Day 25 | 51.86 | 72.44 |
| Day 30 | 43.15 | 71.61 |

Per-image Ultralytics forward-pass timing excludes preprocessing
and postprocessing. These are single measured runs, not end-to-end
latency estimates or evidence of a reliable speedup.

### Interpretation and checkpoint retention

The primary hypothesis was that a training subset enriched in
crack annotations could improve weak-class learning without enlarging
the image budget. Day 30 supports this direction in one matched
pilot: crack AP50-95 is higher than both historical checkpoints at
both sizes. At 480px, compared with Day 25, crack AP rises from
0.5779% to 2.1853% (+1.6074 pp); this is a large relative improvement
from a very low baseline, not reliable crack detection.

At 480px the Day 30 weak-class mean is 6.4912% (+0.5573 pp versus
Day 25 and +1.3411 pp versus Day 20), and recall is 49.76%.
However, precision declines from Day 25's 60.51% to 44.34%;
Day 20's overall mAP50-95 remains 0.3350 pp higher than Day 30
at 480px. Day 30 also sacrifices glass-shatter and tire-flat AP
relative to Day 20 at both sizes. At 320px the overall improvement
over Day 20 is only 0.0243 pp. These effects are descriptive,
not statistically significant claims.

Retain Day 20 / 480px as the leading overall AP baseline.
Retain Day 30 / 320px for crack AP and Day 30 / 480px for weak-class,
recall and mAP50 research. Day 25 remains a separate high-precision
comparison checkpoint. Day 20 / 480px / confidence 0.20 (33.60%
pooled F1) led the previous Day 26 comparison; Day 31 subsequently
identified Day 30 / 480px as the best tested pooled F1 (35.20% at
0.25) and best tested crack F1 (15.19% at 0.10).
All models remain experimental.

### Reproduction commands

```powershell
python scripts/train_crack_focused_model.py --dry-run
python scripts/train_crack_focused_model.py
python scripts/compare_crack_focused_training.py --dry-run
python scripts/compare_crack_focused_training.py
python scripts/visualize_crack_focused_training.py --dry-run
python scripts/visualize_crack_focused_training.py
```

Run from the project root with the existing Python 3.11 virtual
environment activated. The training script requires the verified Day 29
manifest and the historical Day 20/25 training runs and reports; its
preflight refuses to overwrite an existing Day 30 training directory.
Commands are the completed workflow, not a request to retrain in place.
The comparison and visualizer write timestamp-suffixed directories if
their default output already exists. Use `--day25-dir` for a suffixed
Day 25 evaluation directory or `--run-dir` for a suffixed Day 30
evaluation directory when visualizing. Dry runs check inputs without
training, inference or chart creation respectively. Preserve earlier
reports, manifests and checkpoints.

### Generated outputs

Training output (local):

```text
data/processed/training/cpu_pilot_480_20pct_6epochs_scale01_crack_focused/
    args.yaml
    results.csv
    day30_experiment_settings.json
    weights/
        best.pt
        last.pt
```

The run also generated training/validation batch examples, label
preview, results.svg, BoxF1/PR/P/R curves and confusion matrices.
Both checkpoint files were 5,468,250 bytes. Equal file size is not
proof of encoded weight identity; use the SHA-256 hashes recorded
in the experiment settings.

Evaluation output (local):

```text
data/processed/evaluation/
    day30_crack_focused_training/
        checkpoint_crack_focused_comparison.csv
        checkpoint_per_class_comparison.csv
        crack_focused_training_effect.csv
        historical_baseline_check.csv
        experiment_settings.json
        charts/
            overall_metric_comparison.png
            per_class_ap_comparison.png
            weak_class_ap_comparison.png
            crack_ap_comparison.png
            crack_focused_training_effect.png
            inference_time_comparison.png
            epoch_metric_comparison.png
            training_validation_loss.png
```

Report contents: 6 overall rows, 36 per-class rows, 66 comparison
effect rows and 116 historical check rows. The chart script checked
all these reports and the 18 epoch rows (three histories of six
epochs) before generating eight charts. They cover overall metrics,
per-class AP, weak classes, crack AP, same-resolution changes,
inference timing, epoch-wise performance and loss. The figures were
reviewed; the epoch plots use the original 480px training logs,
not the separate matched best-checkpoint evaluations. The visualization
process did not modify source reports or labels.

---

## Day 31 - Controlled Crack-Focused Confidence Diagnostics

Day 31 evaluates whether the Day 30 crack-focused training subset
produces improved object-level detection at practical confidence
thresholds, while keeping the prior checkpoints and original validation
set fixed.

### Experimental protocol and reproducibility

Day 31 extends the Day 26 fixed-confidence protocol to the Day 30
crack-focused checkpoint. It does not train a new model. The three
best checkpoints originate from matched six-epoch CPU YOLO11n runs,
each using 563 training images. The Day 30 crack-focused subset
contains 228 existing crack annotations, compared with 130 for
Day 25 and 109 for Day 20. Other class counts were preserved
relative to Day 25, but the selected images and instance composition
changed. Higher raw training coverage is not itself detection recall.

| Setting | Value |
|---------|-------|
| Checkpoints | Day 20 sorted, Day 25 class-aware, Day 30 crack-focused |
| Original validation | 810 images, 1,744 annotations |
| Validation class counts | Dent 501; scratch 728; crack 177; glass shatter 135; lamp broken 141; tire flat 62 |
| Evaluated sizes | 320px and 480px |
| Device | CPU |
| Model-resolution cases | 6 |
| Single-image inference calls | 4,860 |
| Initial inference confidence | 0.01 |
| Confidence thresholds | 0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90 |
| Detailed GT thresholds | 0.01, 0.05, 0.10, 0.20, 0.25 |
| Standard fixed comparison | 0.25 |
| Matching IoU | 0.50 |
| Lower diagnostic IoU | 0.10 |
| NMS IoU | 0.70 |
| Maximum detections per image | 300 |
| Geometry reference | Nominal 480px projection |
| Reserved test split | Not evaluated |
| Training or label changes | None |

Each case performs one low-confidence inference per image. The
minimum threshold uses the retained predictions; later thresholds
filter those post-NMS predictions by confidence greater than the
specified threshold and repeat object matching. Thus the experiment
does not run separate model inference for each threshold. A correct
match requires the same damage category and IoU of at least 0.50,
with one-to-one matching. TP, FP and FN are pooled across objects:
precision = TP/(TP+FP), recall = TP/(TP+FN), and F1 =
2TP/(2TP+FP+FN). Class-only F1 uses that class's counts.
Weak recall pools the 1,406 dent, scratch and crack annotations.
These operating-point measures are distinct from Ultralytics
validation AP and mAP.

The dry run verified historical reports, checkpoint hashes,
training settings, original label digests and validation identity.
A separate five-image smoke run completed 30 calls, with historical
count comparison intentionally skipped. It was not included in the
full-run results. The full run rechecked Day 20 and Day 25 Day 26
baseline counts across all historical model/size/threshold/class
combinations: 1,680 checks, zero differences. The 116 Day 30
historical AP checks were also verified (maximum reported difference
0.000000 pp). Original validation paths, label hashes and all three
checkpoint hashes were rechecked after evaluation. No original
labels, weights or source reports were changed. The 374-image,
785-annotation test split remains reserved.

### Fixed-confidence pooled metrics (confidence 0.25)

| Checkpoint | Eval size | TP | FP | FN | Precision (%) | Recall (%) | Pooled F1 (%) | Weak recall (%) |
|------------|-----------|---:|---:|---:|--------------:|-----------:|--------------:|----------------:|
| Day 20 | 320px | 336 | 334 | 1,408 | 50.15 | 19.27 | 27.84 | 9.18 |
| Day 20 | 480px | 467 | 579 | 1,277 | 44.65 | 26.78 | 33.48 | 14.15 |
| Day 25 | 320px | 354 | 421 | 1,390 | 45.68 | 20.30 | 28.11 | 12.16 |
| Day 25 | 480px | 458 | 571 | 1,286 | 44.51 | 26.26 | 33.03 | 16.29 |
| Day 30 | 320px | 344 | 289 | 1,400 | 54.34 | 19.72 | 28.94 | 10.17 |
| Day 30 | 480px | 493 | 564 | 1,251 | 46.64 | 28.27 | 35.20 | 16.50 |

At 480px and 0.25, Day 30 gained 26 TP and removed 15 FP versus
Day 20; versus Day 25 it gained 35 TP and removed 7 FP.
FN fell by 26 and 35 respectively. Its pooled F1 improved by
approximately 1.72 and 2.17 percentage points (rounded metrics).
At 320px and 0.25 Day 30 improves pooled F1 over both earlier models,
but weak recall (10.17%) is lower than Day 25 (12.16%).
The gains are not uniform across classes or thresholds.

### Best tested operating points

| Checkpoint | Eval size | Best pooled confidence | Best pooled F1 (%) | Weak recall at pooled point (%) | Best crack confidence | Best crack F1 (%) | Crack recall at crack point (%) |
|------------|-----------|-----------------------:|------------------:|-------------------------------:|----------------------:|-----------------:|-------------------------------:|
| Day 20 | 320px | 0.15 | 29.57 | 13.09 | 0.05 | 5.88 | 5.08 |
| Day 20 | 480px | 0.20 | 33.60 | 17.14 | 0.05 | 6.38 | 5.08 |
| Day 25 | 320px | 0.15 | 29.25 | 16.29 | 0.05 | 6.11 | 3.95 |
| Day 25 | 480px | 0.20 | 33.33 | 18.92 | 0.01 | 7.75 | 15.82 |
| Day 30 | 320px | 0.10 | 32.56 | 19.20 | 0.05 | 11.74 | 13.56 |
| Day 30 | 480px | 0.25 | 35.20 | 16.50 | 0.10 | 15.19 | 13.56 |

Day 30 leads best tested pooled F1 and best tested crack F1 at
both resolutions. At 480px the best crack F1 rises by 8.81 pp
versus Day 20 and 7.44 pp versus Day 25, using each model's own
best tested crack threshold. These are descriptive gains from
low baselines, not accuracy percentages, statistical significance,
or independent test performance. The pooled optimum and crack
optimum are different; applying separate class-specific thresholds
as a combined policy was an untested hypothesis on Day 31;
Day 32 directly evaluates the combined policies.

### Crack detection trade-off at 480px

| Confidence | Day 20 TP / FP | Day 25 TP / FP | Day 30 TP / FP | Day 30 crack recall (%) |
|------------|---------------:|---------------:|---------------:|------------------------:|
| 0.01 | 30 / 1,442 | 28 / 518 | 72 / 2,632 | 40.68 |
| 0.05 | 9 / 96 | 2 / 29 | 33 / 322 | 18.64 |
| 0.10 | 4 / 15 | 1 / 4 | 24 / 115 | 13.56 |
| 0.20 | 0 / 1 | 0 / 0 | 12 / 34 | 6.78 |
| 0.25 | 0 / 0 | 0 / 0 | 7 / 21 | 3.95 |

All rows above use 480px and 177 crack ground-truth annotations.
At confidence 0.10 Day 30 crack precision is 24/139 (17.27%),
recall is 24/177 (13.56%), FN is 153 and F1 is 15.19%.
Lowering confidence to 0.01 raises recall to 40.68% but produces
2,632 false positives (precision 72/2,704 = 2.66%).
At 0.25 the earlier checkpoints have no true crack matches.
Day 30 therefore recovers more cracks, but cannot reliably detect
them at any tested operating point.

### Recall by projected crack geometry

Geometry strata use the same nominal 480px projection for both
320px and 480px inference. Small means projected box area below
1,024 px²; thin means projected shorter side below 16 px.
These are mutually exclusive strata and describe image-space boxes,
not physical damage sizes. The original validation split includes
52 small-and-thin, 23 small-only, 3 thin-only and 99 neither
crack annotations (177 in total).

Correct matches / original annotations at confidence 0.10:

| Exclusive stratum | Day 20 / 320 | Day 25 / 320 | Day 30 / 320 | Day 20 / 480 | Day 25 / 480 | Day 30 / 480 |
|-------------------|-------------:|-------------:|-------------:|-------------:|-------------:|-------------:|
| Small and thin | 1/52 | 0/52 | 0/52 | 1/52 | 0/52 | 3/52 |
| Small only | 0/23 | 0/23 | 0/23 | 3/23 | 0/23 | 2/23 |
| Thin only | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Neither | 3/99 | 2/99 | 12/99 | 0/99 | 1/99 | 19/99 |

Day 30 at 480px recovered 19/99 neither (19.19%) and only 5/78
small-or-thin cracks (6.41%). At 320px all 12 Day 30 matches
were in the neither stratum. More training representation did not
solve small/thin detection. The thin-only denominator of three
is too small for stable inference about that stratum.

### Paired annotation transitions and three-model match patterns

At 480px and confidence 0.10, compare the same ground-truth crack
objects rather than comparing independent totals:

| Pair | Both matched | Baseline only | Day 30 only | Neither |
|------|-------------:|--------------:|------------:|--------:|
| Day 20 vs Day 30 | 3 | 1 | 21 | 152 |
| Day 25 vs Day 30 | 0 | 1 | 24 | 152 |

| Match pattern (confidence 0.10) | 320px | 480px |
|--------------------------------|------:|------:|
| None | 163 | 151 |
| Day 30 only | 9 | 21 |
| Day 25 only | 0 | 1 |
| Day 25 + Day 30 only | 1 | 0 |
| Day 20 only | 1 | 1 |
| Day 20 + Day 30 only | 2 | 3 |
| Day 20 + Day 25 only | 1 | 0 |
| All three | 0 | 0 |
| Total | 177 | 177 |

At 480px and 0.10 the union of all three checkpoints matches just
26 of 177 cracks; 151/177 remain unmatched by all models.
Day 30-only recovery of 21 cracks is meaningful descriptive evidence
of changed detection behavior, not proof of a causal mechanism.
Paired comparisons also reveal losses of previously detected objects.

### Per-class recall at fixed confidence 0.25

| Class | Validation GT | Day 20 / 320 | Day 25 / 320 | Day 30 / 320 | Day 20 / 480 | Day 25 / 480 | Day 30 / 480 |
|-------|--------------:|-------------:|-------------:|-------------:|-------------:|-------------:|-------------:|
| Dent | 501 | 6.6% | 7.4% | 7.6% | 9.4% | 10.4% | 16.6% |
| Scratch | 728 | 12.8% | 18.4% | 14.0% | 20.9% | 24.3% | 19.5% |
| Crack | 177 | 1.7% | 0.0% | 1.7% | 0.0% | 0.0% | 4.0% |
| Glass shatter | 135 | 71.1% | 71.9% | 85.2% | 94.8% | 87.4% | 93.3% |
| Lamp broken | 141 | 53.2% | 29.8% | 34.0% | 62.4% | 41.1% | 58.2% |
| Tire flat | 62 | 58.1% | 71.0% | 61.3% | 83.9% | 85.5% | 85.5% |

Recall is rounded to one decimal as in the saved chart. Scratch
recall falls relative to Day 25 at both sizes; Day 30 improves dent
and crack recall at 480px, but glass and lamp recall remain below
Day 20 at 480px. Weak recall is pooled over 1,406 annotations
(dent, scratch and crack), not an equally weighted mean of class AP.

### Fixed-confidence error decomposition (confidence 0.25)

| Error event | Day 20 / 320 | Day 25 / 320 | Day 30 / 320 | Day 20 / 480 | Day 25 / 480 | Day 30 / 480 |
|-------------|-------------:|-------------:|-------------:|-------------:|-------------:|-------------:|
| Classification | 39 | 55 | 32 | 56 | 80 | 60 |
| Localization | 62 | 124 | 64 | 87 | 100 | 105 |
| Class + location | 47 | 63 | 39 | 65 | 80 | 68 |
| Extra overlapping | 32 | 46 | 37 | 89 | 102 | 84 |
| Unmatched prediction | 154 | 133 | 117 | 282 | 209 | 247 |
| Missed GT | 1,260 | 1,148 | 1,265 | 1,069 | 1,026 | 1,018 |

Classification, localization and combined paired errors contribute
to both FP and FN; extra overlapping and unmatched predictions
contribute to FP; missed GT contributes to FN. At 480px Day 30
unpaired missed GT fell to 1,018 but localization errors increased
to 105. Missed GT is the dominant error event, and is not identical
to total FN. Threshold adjustment alone cannot recover every missed
object. The separate error categories are diagnostic assignments,
not proof that source annotations are wrong.

### Interpretation and experimental checkpoint policy

- Day 20 / 480px remains the leading overall validation mAP50-95
  baseline (34.0500%); Day 30 / 480px achieved 33.7150%.
- Day 30 / 320px retains the best crack AP50-95 (2.3005%).
- Day 30 / 480px retains the best weak-class mean AP50-95 (6.4912%)
  and achieves the best tested pooled F1 (35.20% at 0.25) and crack
  F1 (15.19% at 0.10) among the six Day 31 cases.
- Day 25 remains a class-aware comparison; Day 18 and Day 20
  remain historical references.
- Day 31 supports further crack-focused research, not deployment.
  Even the best crack F1 point leaves 153/177 cracks unmatched.
  The original validation set was used for operating-point selection;
  a separate test set has not been evaluated.

No inference policy is promoted to production. Single-seed, six-epoch
training and repeated validation reuse limit generalization. Same
image budget does not imply identical label distribution, object
density or context; causal effects of the extra crack examples are
not isolated. At the end of Day 31 the proposed next controlled
experiment was to study class-specific thresholds and/or
localization-sensitive small-damage diagnostics using existing
checkpoints before further training. Day 32 subsequently completed
the class-specific policy planning and direct verification. Thresholds
were verified as complete vectors on validation, including false
positives; a final policy still needs to be locked before reserved
test evaluation. Independent expert
review of the 13 unresolved Day 28 annotations remains pending.

### Reproduction commands

```powershell
python scripts/compare_crack_focused_confidence.py --dry-run
python scripts/compare_crack_focused_confidence.py --limit 5
python scripts/compare_crack_focused_confidence.py
python scripts/visualize_crack_focused_confidence.py --dry-run
python scripts/visualize_crack_focused_confidence.py
```

Run from the project root with the existing Python 3.11 virtual
environment activated. The comparison reuses Day 26's evaluator and
matcher, Day 30's checkpoint and dataset integrity checks and the
existing YOLO11n CPU environment. The five-image smoke run writes a
separate smoke directory and is not a full evaluation. Full comparison
runs write a timestamp-suffixed directory if the default exists.
Use `--day25-dir`, `--day26-dir` or `--day30-dir` if the associated
historical reports are stored in suffixed directories. Use `--run-dir`
to visualize a specific full Day 31 report directory. Dry runs verify
inputs without inference or chart creation. Preserve prior outputs.

### Generated reports and statistical visualizations

The full run generated the following local artifacts. The five-image
smoke run is stored separately under
`data/processed/evaluation/day31_crack_focused_confidence_smoke/`.

```text
data/processed/evaluation/
    day31_crack_focused_confidence/
        checkpoint_threshold_comparison.csv
        per_class_threshold_comparison.csv
        error_type_comparison.csv
        fixed_threshold_comparison.csv
        fixed_threshold_effect.csv
        best_operating_points.csv
        best_crack_operating_points.csv
        size_stratified_recall.csv
        crack_geometry_recall.csv
        paired_weak_class_summary.csv
        three_model_match_patterns.csv
        ground_truth_details.csv
        crack_paired_transitions.csv
        historical_baseline_check.csv
        experiment_settings.json
        crack_examples/
        charts/
            pooled_f1_confidence.png
            precision_recall_confidence.png
            fixed_threshold_metrics.png
            fixed_threshold_counts.png
            best_pooled_operating_points.png
            best_crack_operating_points.png
            weak_and_crack_confidence_recall.png
            per_class_fixed_recall.png
            crack_confidence_tradeoff.png
            crack_recall_false_positive_tradeoff.png
            crack_geometry_recall.png
            crack_paired_transitions.png
            paired_weak_class_changes.png
            three_model_crack_match_patterns.png
            fixed_threshold_error_types.png
```

| Report | Verified full-run rows |
|--------|------------------------:|
| Overall threshold results | 72 |
| Per-class threshold results | 432 |
| Error-type results | 504 |
| Fixed-confidence comparison | 6 |
| Fixed-confidence effects | 132 |
| Best tested pooled points | 6 |
| Best tested crack points | 6 |
| Detailed GT assignments | 52,320 |
| Size-stratified recall | 1,200 |
| Exclusive crack geometry results | 120 |
| Paired weak-class summary | 120 |
| Paired crack transitions | 5,310 |
| Three-model match patterns | 320 |
| Historical count checks | 1,680 |

The visualization script checked report consistency and historical count
reproducibility before generating all fifteen charts. The charts show
pooled F1, precision and recall, fixed-confidence counts and errors,
best tested operating points, confidence sensitivity of weak classes,
crack true-positive/false-positive trade-offs, geometry recall, paired
object transitions and three-model match patterns. Source reports,
original labels and checkpoint weights were not modified.

---

## Day 32 - Class-Specific Confidence Policy Optimization and Direct Verification

Day 32 studies whether individual damage-class confidence filters
can improve object-level F1 without new training or a larger dataset.
It follows the Day 31 single-global-threshold sweep, performs exact
finite-grid policy planning, directly verifies the complete mixed
threshold vectors, and generates statistical visualizations.

### Experimental inputs and controlled protocol

| Parameter | Value |
|-----------|-------|
| Checkpoints | Day 20 sorted; Day 25 class-aware; Day 30 crack-focused |
| Architecture | YOLO11n, six damage classes |
| Training budget of existing models | 563 unique images and six epochs each |
| Evaluation resolutions | 320px and 480px |
| Device | CPU |
| Original validation data | 810 images, 1,744 annotations |
| Weak-class annotations | 1,406 (dent 501, scratch 728, crack 177) |
| Other class annotations | Glass shatter 135, lamp broken 141, tire flat 62 |
| Confidence grid | 0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90 |
| Initial inference confidence | 0.01 |
| Matching IoU / lower diagnostic IoU | 0.50 / 0.10 |
| NMS IoU / max_det | 0.70 / 300 |
| Geometry reference | Nominal 480px projection |
| Policies per model/resolution | 5 |
| Logical policy cases | 30 (3 checkpoints x 2 resolutions x 5 policies) |
| Distinct model/resolution/policy vectors | 29 |
| Fresh full verification inference calls | 4,860 (3 x 2 x 810) |
| Direct rematch calls | 23,490 (29 x 810) |
| New training, label or weight changes | None |
| Reserved test split | 374 images, 785 annotations; not evaluated |

Original CarDD splits and annotation identities remain unchanged:
2,816 training images (6,211 annotations), 810 validation images
(1,744 annotations), and 374 test images (785 annotations), for
4,000 images and 8,740 annotations. The existing Day 20, Day 24
and Day 29 training manifests are preserved; Day 25 and Day 30
refer to models trained on the latter two manifests. No new labels,
subsets, model weights or annotation corrections were created.

The planning script checks the Day 31 full reports, original
validation path and label hashes, historical checkpoint identities,
matched six-epoch training settings and Day 30 evaluation records.
It reuses verified Day 31 class counts at all 12 thresholds, not
new predictions. The Day 31 historical 1,680 checks and Day 30
historical 116 metric checks were verified as part of preflight.

Verification uses one fresh minimum-confidence prediction pass per
image for each model/resolution. The 0.01 option retains all original
minimum-confidence post-NMS detections; for higher thresholds, each
prediction must have confidence strictly greater than its own predicted
class threshold. Predictions cannot be recovered if omitted by initial
confidence, NMS or the 300-detection cap. Duplicate threshold vectors
share a matching result (Day 30 / 480px fixed and best-global vectors
are identical). This is post-NMS filtering, not an alternative
NMS algorithm or per-class confidence applied before NMS.

The existing Day 31 matcher independently assigns same-class one-to-one
correct matches at IoU at least 0.50 before diagnostic error pairing.
These first-stage correct matches are class-separable on a fixed
post-NMS prediction set. Diagnostic error categories involving different
classes are not separable and were measured again via direct rematching
rather than added from the individual confidence tables.

### Five confidence policies

| Policy | Selection rule |
|--------|----------------|
| `fixed_025` | Confidence 0.25 for every damage class |
| `best_global_f1` | Choose one common threshold that maximizes pooled F1 on the 12-point grid |
| `crack_override` | Keep the best global threshold except crack, which uses its best class F1 threshold |
| `classwise_f1` | Independently maximize each class F1 (equivalently maximize equal-weight macro F1 on this grid) |
| `pooled_f1_optimal` | Exactly maximize pooled F1 over all six independent class-threshold choices |

Global and classwise ties prefer the higher threshold; the pooled
optimizer's integer-residual subproblem prefers higher TP and then
higher threshold on ties. Each model/resolution receives its own
threshold vector; these are not one deployment-wide set of thresholds.

### Exact finite-grid optimizer

The six independent class choices each come from the same 12 discrete
thresholds. The Cartesian grid contains 12^6 = 2,985,984 vectors
per model/resolution (17,915,904 across the six cases). The script
does not brute-force enumerate these combinations.

For class c, let G_c be its unchanged ground-truth count, TP_c(t)
its correct matches at threshold t, and P_c(t) its prediction count
(TP_c + FP_c). Pooled F1 is the ratio

```text
F1_pooled = 2 * sum(TP_c) / sum(G_c + P_c)
```

For a trial rational score q = n/d, maximize this exact integer
residual independently for each class and sum the six maxima:

```text
R(q) = sum_c max_t [ 2 * TP_c(t) * d - n * (G_c + P_c(t)) ]
```

Each positive residual identifies a feasible vector with a strictly
higher ratio. Replace the trial ratio with that vector's exact
fraction and repeat. When the maximum integer residual is zero,
no grid vector can achieve a strictly larger pooled F1. All six
cases ended with residual zero. This certifies pooled-F1 optimality
only on these retained Day 31 prediction counts and this finite
threshold grid. It does not establish an optimal continuous cutoff,
calibrated probabilities, independently tested generalization,
optimal training, or deployment readiness.

Pooled precision = TP/(TP+FP), pooled recall = TP/(TP+FN), and
pooled F1 = 2TP/(2TP+FP+FN). Macro F1 is the arithmetic mean of the
six class F1 values, assigning each class equal weight. Crack F1
uses only the crack class. Weak recall pools dent, scratch and crack
ground truth, rather than averaging their recalls. These detection
metrics are not AP, mAP, classification accuracy or physical damage
severity.

### Verification and reproducibility

- Planning completed with 30 overall policy rows, 180 per-class
  rows, 24 same-case effects versus best global, 30 threshold
  vectors in settings and six exact pooled-optimality certificates.
- The full direct verification reconstructed every planned policy,
  matched all 1,050 planned count comparisons (30 overall and 180
  class rows x five integer count fields), and matched all 84
  historical Day 31 global error-count comparisons (six cases x
  two global policies x seven event types). Zero differences
  across 1,134 new Day 32 checks.
- All three checkpoint hashes, original validation paths and label
  hashes, plan source hashes and historical report identities passed
  the checks. The visualization verifies the plan/source identities,
  full report rows, exact certificates and counts before plotting.
- Both visualization dry run and actual generation succeeded, with
  all 15 expected PNG files listed in the user's terminal. No
  inference or training was performed during visualization and
  source reports, labels and checkpoint weights were unchanged.

The results below and chart-generation status are recorded from the
successful local console outputs; exact unrounded CSV values and
individual chart contents were not supplied for a separate review.

### Full directly verified policy comparison

| Checkpoint | Eval size | Policy | Pooled F1 (%) | Macro F1 (%) | Crack F1 (%) | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Day 20 | 320px | `fixed_025` | 27.84 | 38.37 | 3.31 | 336 | 334 | 1408 |
| Day 20 | 320px | `best_global_f1` | 29.57 | 39.73 | 3.26 | 424 | 700 | 1320 |
| Day 20 | 320px | `crack_override` | 28.76 | 40.17 | 5.88 | 430 | 816 | 1314 |
| Day 20 | 320px | `classwise_f1` | 28.23 | 41.93 | 5.88 | 486 | 1213 | 1258 |
| Day 20 | 320px | `pooled_f1_optimal` | 30.79 | 38.54 | 3.31 | 428 | 608 | 1316 |
| Day 20 | 480px | `fixed_025` | 33.48 | 41.40 | 0.00 | 467 | 579 | 1277 |
| Day 20 | 480px | `best_global_f1` | 33.60 | 40.58 | 0.00 | 512 | 792 | 1232 |
| Day 20 | 480px | `crack_override` | 33.06 | 41.64 | 6.38 | 521 | 887 | 1223 |
| Day 20 | 480px | `classwise_f1` | 33.05 | 45.86 | 6.38 | 514 | 852 | 1230 |
| Day 20 | 480px | `pooled_f1_optimal` | 34.63 | 43.14 | 2.19 | 533 | 801 | 1211 |
| Day 25 | 320px | `fixed_025` | 28.11 | 38.04 | 0.00 | 354 | 421 | 1390 |
| Day 25 | 320px | `best_global_f1` | 29.25 | 39.61 | 0.00 | 439 | 819 | 1305 |
| Day 25 | 320px | `crack_override` | 29.23 | 40.62 | 6.11 | 446 | 862 | 1298 |
| Day 25 | 320px | `classwise_f1` | 30.47 | 42.33 | 6.11 | 473 | 888 | 1271 |
| Day 25 | 320px | `pooled_f1_optimal` | 31.02 | 39.60 | 2.13 | 467 | 800 | 1277 |
| Day 25 | 480px | `fixed_025` | 33.03 | 39.98 | 0.00 | 458 | 571 | 1286 |
| Day 25 | 480px | `best_global_f1` | 33.33 | 39.74 | 0.00 | 500 | 756 | 1244 |
| Day 25 | 480px | `crack_override` | 29.78 | 41.03 | 7.75 | 528 | 1274 | 1216 |
| Day 25 | 480px | `classwise_f1` | 30.89 | 45.45 | 7.75 | 565 | 1349 | 1179 |
| Day 25 | 480px | `pooled_f1_optimal` | 34.65 | 43.68 | 1.10 | 496 | 623 | 1248 |
| Day 30 | 320px | `fixed_025` | 28.94 | 38.59 | 3.11 | 344 | 289 | 1400 |
| Day 30 | 320px | `best_global_f1` | 32.56 | 42.12 | 9.27 | 515 | 904 | 1229 |
| Day 30 | 320px | `crack_override` | 31.81 | 42.53 | 11.74 | 527 | 1042 | 1217 |
| Day 30 | 320px | `classwise_f1` | 31.58 | 45.19 | 11.74 | 500 | 923 | 1244 |
| Day 30 | 320px | `pooled_f1_optimal` | 33.60 | 42.77 | 3.33 | 477 | 618 | 1267 |
| Day 30 | 480px | `fixed_025` | 35.20 | 43.13 | 6.83 | 493 | 564 | 1251 |
| Day 30 | 480px | `best_global_f1` | 35.20 | 43.13 | 6.83 | 493 | 564 | 1251 |
| Day 30 | 480px | `crack_override` | 35.03 | 44.52 | 15.19 | 510 | 658 | 1234 |
| Day 30 | 480px | `classwise_f1` | 34.79 | 48.63 | 15.19 | 615 | 1176 | 1129 |
| Day 30 | 480px | `pooled_f1_optimal` | 36.09 | 47.56 | 13.60 | 525 | 640 | 1219 |

### Exact pooled-F1 improvement over the best global cutoff

| Checkpoint | Size | Best global F1 (%) | Exact pooled-optimal F1 (%) | Change (pp) |
| --- | --- | --- | --- | --- |
| Day 20 | 320px | 29.57 | 30.79 | +1.22 |
| Day 20 | 480px | 33.60 | 34.63 | +1.03 |
| Day 25 | 320px | 29.25 | 31.02 | +1.77 |
| Day 25 | 480px | 33.33 | 34.65 | +1.32 |
| Day 30 | 320px | 32.56 | 33.60 | +1.04 |
| Day 30 | 480px | 35.20 | 36.09 | +0.89 |

### Day 30 / 480px confidence policy vectors

| Policy | Dent | Scratch | Crack | Glass shatter | Lamp broken | Tire flat |
| --- | --- | --- | --- | --- | --- | --- |
| `fixed_025` | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |
| `best_global_f1` | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |
| `crack_override` | 0.25 | 0.25 | 0.10 | 0.25 | 0.25 | 0.25 |
| `classwise_f1` | 0.10 | 0.15 | 0.10 | 0.65 | 0.25 | 0.50 |
| `pooled_f1_optimal` | 0.25 | 0.20 | 0.15 | 0.50 | 0.25 | 0.50 |

### Day 30 / 480px effects versus best global policy

| Policy | Precision (%) | Recall (%) | Pooled F1 change (pp) | Macro F1 change (pp) | Crack F1 change (pp) | Delta TP | Delta FP | Delta FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fixed_025` | 46.64 | 28.27 | +0.00 | +0.00 | +0.00 | +0 | +0 | +0 |
| `best_global_f1` | 46.64 | 28.27 | +0.00 | +0.00 | +0.00 | +0 | +0 | +0 |
| `crack_override` | 43.66 | 29.24 | -0.17 | +1.39 | +8.36 | +17 | +94 | -17 |
| `classwise_f1` | 34.34 | 35.26 | -0.41 | +5.50 | +8.36 | +122 | +612 | -122 |
| `pooled_f1_optimal` | 45.06 | 30.10 | +0.89 | +4.43 | +6.77 | +32 | +76 | -32 |

Percentage-point changes use the rounded terminal values; precision and
recall are calculated from the verified integer counts.

### Day 30 / 480px crack trade-off

| Policy | Crack TP / 177 | Crack FP | Crack FN | Crack precision (%) | Crack recall (%) | Crack F1 (%) |
| --- | --- | --- | --- | --- | --- | --- |
| `fixed_025` | 7/177 | 21 | 170 | 25.00 | 3.95 | 6.83 |
| `best_global_f1` | 7/177 | 21 | 170 | 25.00 | 3.95 | 6.83 |
| `crack_override` | 24/177 | 115 | 153 | 17.27 | 13.56 | 15.19 |
| `classwise_f1` | 24/177 | 115 | 153 | 17.27 | 13.56 | 15.19 |
| `pooled_f1_optimal` | 17/177 | 56 | 160 | 23.29 | 9.60 | 13.60 |

### Interpretation of verified policies

- The exact pooled-optimal policy beats the single global F1 optimum
  in all six model/resolution cases, confirming that the shared
  threshold is a restriction on this validation grid. The improvement
  is modest in the strongest case: 36.09% versus 35.20% (approximately
  +0.89 percentage points at reported precision), with 32 additional
  TP, 76 additional FP and 32 fewer FN at Day 30 / 480px.
- Day 30 / 480px classwise F1 maximizes macro F1 (48.63% versus
  43.13%; +5.50 pp), but its pooled F1 is 34.79% versus 35.20%
  and it produces 612 additional FP. Equal-weight class F1 and
  pooled F1 represent different operating objectives.
- Crack override changes only the crack threshold from 0.25 to 0.10
  for Day 30 / 480px. It raises crack F1 from 6.83% to 15.19%
  (+8.36 pp, about 122% relative improvement from a very weak
  baseline), with 17 extra crack TP and 94 extra crack FP. Pooled F1
  slips by approximately 0.17 pp. It does not improve the crack
  optimum already observed at confidence 0.10 on Day 31.
- The pooled-optimal Day 30 / 480px vector uses crack confidence
  0.15: it detects 17/177 cracks (9.60% crack recall), with 56
  crack FP and 160 crack FN. This is a potentially useful balance
  to study, not a reliable detector. The classwise and crack-override
  policies recover 24/177 cracks (13.56% recall) at the cost of
  115 crack FP and 153 crack FN. Crack recovery remains poor.
- Maximizing pooled F1 is not the same as maximizing crack F1:
  at Day 30 / 320px pooled F1 improves from 32.56% to 33.60%,
  while crack F1 declines from 9.27% to 3.33% versus the best
  global policy. Use the metric aligned with the intended task.
- Counts of cross-class classification/localization errors and
  transitions are derived from direct rematching; the plan alone
  cannot establish them. Geometry recall is reported for exclusive
  nominal 480px strata (small-and-thin, small-only, thin-only and
  neither), with small defined as area below 1,024 px^2 and thin
  as shorter side below 16px. These are not physical damage
  dimensions. Paired analysis follows each annotation between
  the best-global policy and every alternative within the same
  model/resolution. Small/thin cracks remain a major concern;
  the thin-only validation stratum contains just three objects.

No checkpoint or deployment policy is promoted on Day 32.
Day 20 / 480px remains the best measured overall validation
mAP50-95 (34.0500%); Day 30 / 320px remains the crack AP50-95
leader (2.3005%), and Day 30 / 480px remains the weak-class mean
AP50-95 leader (6.4912%). Those are Day 30 AP-comparison results.
Day 32 changes only post-NMS operating-point analysis and supplies
no new AP/mAP measurements. Retain Day 25 and historical checkpoints
for comparisons. The best observed pooled and macro F1 policies
and the tied best crack F1 policies are separate research candidates.

All thresholds were selected and then verified on the same original
validation images. Exact count agreement demonstrates reproducibility,
not generalization or statistical significance. Repeated validation
reuse can overfit threshold selection. No cost-aware or recall
constraint was optimized, and F1 alone does not capture inspection
risk, class-specific failure costs, probability calibration, or
end-to-end latency. Independent expert review of the 13 unresolved
Day 28 candidates, full-dataset training and independent reserved-test
evaluation remain pending. The application default thresholds have
not been changed. A future operating policy should be specified in
advance and validated on held-out data after the development choices
are frozen.

### Reproduction commands

```powershell
python scripts/optimize_class_specific_confidence.py --dry-run
python scripts/optimize_class_specific_confidence.py
python scripts/verify_class_specific_confidence.py --dry-run
python scripts/verify_class_specific_confidence.py --limit 5
python scripts/verify_class_specific_confidence.py
python scripts/visualize_class_specific_confidence.py --dry-run
python scripts/visualize_class_specific_confidence.py
```

Use the project root and the existing Python 3.11 CPU environment.
Planning reads and verifies Day 31 reports, calculates policies and
writes a plan without model inference. Verification rederives the plan
and executes the full original validation evaluation. The five-image
smoke test is separate (30 fresh inference calls and 145 rematches);
its counts are not full validation counts. Smoke output is written to
`day32_class_specific_confidence_verification_smoke/`. The full
verification must pass before visualization. The three dry runs create
no reports or charts; they check inputs and settings.

The scripts preserve existing outputs by using timestamp-suffixed
directories if necessary. Pass `--plan-dir` to select the actual plan
when verifying; pass `--run-dir` and, if needed, `--plan-dir` or
`--day31-dir` to visualize a particular full verification. Historical
report directory overrides are available as documented by each script's
`--help`. Never use a smoke directory for the full visualizer.

### Local reports and statistical visualization

The planning stage writes four CSVs and one JSON record. Full
verification writes ten CSVs and one JSON record. The experiment
settings record all vectors, matching and geometry settings,
checkpoint and dataset identity hashes, source report hashes,
and reproducibility counts. The generated data, weights and
charts remain local and are not committed with source code.

```text
data/processed/evaluation/
    day32_class_specific_confidence_plan/
        policy_comparison.csv
        per_class_policy_comparison.csv
        policy_effect_vs_best_global.csv
        pooled_optimizer_trace.csv
        experiment_settings.json
    day32_class_specific_confidence_verification/
        policy_comparison.csv
        per_class_policy_comparison.csv
        policy_error_types.csv
        policy_effect_vs_best_global.csv
        ground_truth_policy_details.csv
        crack_geometry_recall.csv
        paired_policy_summary.csv
        crack_policy_transitions.csv
        planned_count_check.csv
        global_error_check.csv
        experiment_settings.json
        charts/
            pooled_f1_policy_comparison.png
            macro_f1_policy_comparison.png
            crack_f1_policy_comparison.png
            class_specific_thresholds.png
            day30_policy_metrics.png
            day30_policy_counts.png
            day30_crack_tradeoff.png
            day30_per_class_f1.png
            day30_policy_effect.png
            day30_crack_geometry_recall.png
            day30_crack_paired_transitions.png
            day30_weak_class_paired_changes.png
            day30_policy_error_types.png
            pooled_optimizer_convergence.png
            direct_verification_reproducibility.png
```

| Direct verification report | Verified rows / record |
| --- | --- |
| `policy_comparison.csv` | 30 |
| `per_class_policy_comparison.csv` | 180 |
| `policy_error_types.csv` | 210 |
| `policy_effect_vs_best_global.csv` | 24 |
| `ground_truth_policy_details.csv` | 52,320 |
| `crack_geometry_recall.csv` | 120 |
| `paired_policy_summary.csv` | 192 |
| `crack_policy_transitions.csv` | 4,248 |
| `planned_count_check.csv` | 1,050 |
| `global_error_check.csv` | 84 |
| `experiment_settings.json` | One JSON record |


The 52,320 GT detail rows correspond to 1,744 annotations x
30 logical cases, not 52,320 distinct annotations. The 120 crack
geometry rows correspond to four exclusive strata x 30 cases.
The 192 paired-summary rows represent six cases x four alternatives
x eight groups (six classes, weak and all); the 4,248 crack
transition rows represent six cases x four alternatives x 177 cracks.
GT image/annotation identities and geometry, event accounting,
paired counts and summary consistency were verified.

All 15 visualization files were generated successfully. They cover
overall, macro and crack F1 for all five policies and six cases;
selected class thresholds; Day 30 metrics, counts, crack trade-offs,
per-class F1, effects, geometry recall, paired transitions, paired
weak-class changes, error types, exact optimizer convergence and
direct verification reproducibility. Chart results are descriptive
validation comparisons and not new inference.

---

## Day 33 - Weak-Class Localization Audit and Persistent Failure Analysis

Day 33 investigates the remaining failure modes after Day 32
confidence-policy optimization. Rather than train another model
or search for new thresholds, it reuses the full directly verified
Day 32 annotation-level reports and decomposes errors into
classification, localization, combined errors and unpaired misses.
The original validation set and model candidates remain unchanged.

### Controlled audit scope

| Item | Day 33 setting |
|------|----------------|
| Checkpoints | Day 20 sorted-path, Day 25 class-aware, Day 30 crack-focused YOLO11n |
| Evaluation resolutions inherited from Day 32 | 320px and 480px |
| Logical policy cases | 3 checkpoints x 2 resolutions x 5 policies = 30 |
| Validation images | 810 |
| Unique validation annotations | 1,744 |
| Weak classes | Dent 501, scratch 728, crack 177 (1,406 total) |
| Detailed GT events | 52,320 (1,744 x 30) |
| Correct-match criterion | Same class, IoU >= 0.50 |
| Lower diagnostic overlap criterion (inherited) | 0.10 |
| Geometry | Nominal 480px projected annotation boxes |
| Baseline for paired transitions | Best-global pooled-F1 policy within each checkpoint/resolution |
| New inference calls / training runs | 0 / 0 |
| Reserved test set | Not evaluated |

The five policies are the unchanged Day 32 vectors:
`fixed_025`, `best_global_f1`, `crack_override`,
`classwise_f1` and `pooled_f1_optimal`. The fixed and best-global
policies coincide for Day 30 / 480px. Five logical policies do not
imply five distinct threshold vectors or independent observations.

Input: full, non-smoke output from
`data/processed/evaluation/day32_class_specific_confidence_verification/`,
with its Day 32 planning and historical source reports. The audit
reuses Day 32 verification routines, checks source identities,
the six exact optimizer certificates and all 1,134 planned and
historical count checks (1,050 + 84). It validates unique
(image, GT index) identities, class IDs, projected geometry and
class/event totals against the direct reports. The source hash
snapshots guard against changes during analysis. Output metadata
records source and report SHA256 fingerprints, checkpoint and
validation identities, inherited settings and row counts.

### Ground-truth failure partition

For each policy case each GT annotation is assigned exactly
one mutually exclusive event:

| Event | Meaning |
|-------|---------|
| True positive | Correct same-class match at IoU >= 0.50 |
| Classification only | Assigned wrong-class prediction at sufficient overlap |
| Localization only | Assigned same-class prediction with insufficient overlap for a TP |
| Classification and localization | Assigned prediction with both class and localization errors |
| Missed ground truth | No assigned prediction under the existing diagnostic rules |

TP + FN equals the GT denominator; classification, localization,
combined and missed GT together partition FN. Combined events count
in both localization-involved and classification-involved summaries,
so those two summary percentages are not additive. The original
Day 32 class-level FP counts include prediction-only FP, while
GT event records do not. Diagnostic pairs are not additional TP.

### Day 30 / 480px weak-class failure comparison

| Policy | Class | GT | Correct | Class only | Loc only | Both | Missed GT |
|--------|-------|---:|--------:|-----------:|---------:|-----:|----------:|
| Fixed 0.25 / best global (identical) | Dent | 501 | 83 | 35 | 33 | 36 | 314 |
| Fixed 0.25 / best global (identical) | Scratch | 728 | 142 | 15 | 59 | 25 | 487 |
| Fixed 0.25 / best global (identical) | Crack | 177 | 7 | 1 | 10 | 6 | 153 |
| Crack override | Dent | 501 | 83 | 37 | 33 | 38 | 310 |
| Crack override | Scratch | 728 | 142 | 18 | 59 | 31 | 478 |
| Crack override | Crack | 177 | 24 | 1 | 19 | 6 | 127 |
| Classwise F1 | Dent | 501 | 135 | 31 | 62 | 29 | 244 |
| Classwise F1 | Scratch | 728 | 204 | 22 | 77 | 37 | 388 |
| Classwise F1 | Crack | 177 | 24 | 2 | 19 | 11 | 121 |
| Pooled optimal | Dent | 501 | 83 | 34 | 33 | 29 | 322 |
| Pooled optimal | Scratch | 728 | 168 | 13 | 64 | 23 | 460 |
| Pooled optimal | Crack | 177 | 17 | 1 | 16 | 4 | 139 |

Weak-class pooled true positives are 232 for fixed/best global,
249 for crack override, 363 for classwise F1 and 268 for pooled
optimal. Classwise F1 has 1,043 weak-class false negatives:
55 classification-only, 158 localization-only, 77 combined and
753 unpaired missed GT. The missed-GT event accounts for
753/1,043 (72.20%) of weak-class FN. This is a rate among FN,
not a rate among all weak-class annotations.

### Persistent failures across the five policies

| Group | GT | Matched by all | Matched by some (not all) | Never correctly matched | Never matched (%) | Missed GT in all five |
|-------|---:|---------------:|--------------------------:|------------------------:|------------------:|----------------------:|
| Dent | 501 | 83 | 52 | 366 | 73.05% | 231 |
| Scratch | 728 | 142 | 62 | 524 | 71.98% | 381 |
| Crack | 177 | 7 | 17 | 153 | 86.44% | 120 |
| Weak classes | 1,406 | 232 | 131 | 1,043 | 74.18% | 732 |

The last column is a subset of never matched. For Day 30 / 480px,
732/1,406 (52.06%) weak annotations were unpaired missed GT in
every policy, while 311 of the 1,043 never-correctly-matched
objects had at least one diagnostic pair that did not qualify
as a correct detection. Persistent misses do not distinguish
absent predictions, NMS suppression, low confidence or assignment
competition. These counts describe one model/resolution under
the five tested policies only; they do not imply that no other
operating point or future model could detect the annotations.

### Geometry-stratified weak-class recall

Use the same nominal 480px projection for both resolutions.
Small means projected area below 1,024 px^2; thin means
shorter projected box side below 16px. The four mutually
exclusive groups below retain the same 1,406 weak GT denominators.
Values are correct matches / GT.

| Class (Day 30 / 480px, classwise F1) | Small and thin | Small only | Thin only | Neither |
|-------------------------------------|---------------:|-----------:|----------:|--------:|
| Dent | 0/10 | 0/16 | N/A (n=0) | 135/475 |
| Scratch | 0/13 | 0/19 | 0/6 | 204/690 |
| Crack | 3/52 | 2/23 | 0/3 | 19/99 |
| Weak classes | 3/75 | 2/58 | 0/9 | 358/1,264 |

Small-or-thin: 5/142 (3.52% recall); neither: 358/1,264
(28.32%). The same 26 small-or-thin dents and 38 small-or-thin
scratches never match under any of the five policies. Among
78 small-or-thin cracks, 73 never correctly match. The
thin-only crack stratum has only three annotations and the
thin-only dent stratum is empty, so neither supports broad
generalization. The printed N/A is not zero recall. These
are projected bounding-box dimensions, not damage surface area,
physical damage thickness or confirmed annotation-quality flags.

### Persistent failure counts by geometry

For the Day 30 / 480px case, the first number in each pair is
never correctly matched and the second is missed (unpaired GT)
in every policy; denominators are the original GT counts.

| Class | Small and thin | Small only | Thin only | Neither |
|-------|----------------|------------|-----------|---------|
| Dent | 10/10; 10/10 | 16/16; 16/16 | N/A | 340/475; 205/475 |
| Scratch | 13/13; 13/13 | 19/19; 17/19 | 6/6; 5/6 | 486/690; 346/690 |
| Crack | 49/52; 45/52 | 21/23; 20/23 | 3/3; 3/3 | 80/99; 52/99 |

### Paired event transitions and localization evidence

Comparisons track the same GT object from the best-global policy
to each alternative, within a single checkpoint/resolution.
For Day 30 / 480px classwise F1:

| Best-global event | Becomes correct |
|-------------------|----------------:|
| Already correct | 232 retained |
| Classification only | 11 |
| Localization only | 19 |
| Classification and localization | 5 |
| Missed GT | 96 |
| Total correct under classwise F1 | 363 |

All 232 previously correct weak matches remain correct; 131
additional weak objects become correct. The crack subset
retains all seven baseline correct matches and adds 17
(14 previously missed and three previously localization-only).
Pooled optimal retains the 232 baseline matches and adds
36 weak matches, including ten cracks. These are descriptive
paired changes from policy filtering and rematching; they are
not evidence of newly learned features.

The assigned GT-to-prediction class matrix for Day 30 / 480px
classwise F1 contains 48 dent-to-scratch and 34 scratch-to-dent
assignments; six cracks are assigned to dent, six to scratch and
one to lamp broken. There are 43 same-class crack assignments
(24 true positives and 19 localization-only failures) and
121 unpaired crack GT events. The diagonal includes same-class
localization errors and prediction-only FP are excluded; this
is not a conventional full confusion matrix.

Among the 24 assigned correct crack pairs, 16 have stored overlap
in [0.50, 0.75) and eight in [0.75, 1.00]. Among the 19 crack
localization-only pairs, nine are below 0.25 and ten are in
[0.25, 0.50). The overlap bins summarize assigned events;
they are not maxima across all proposals and do not estimate
how many matches an alternative IoU threshold could recover.
No counterfactual rematching at a different IoU was performed.

### False-positive versus recall trade-off

The following are the three distinct crack operating points of
the five Day 32 policies using Day 30 / 480px. They remain
unchanged on Day 33.

| Policy | Crack cutoff | TP / GT | Crack FP | Crack FN | Crack recall | Crack F1 |
|--------|-------------:|--------:|---------:|---------:|-------------:|---------:|
| Fixed 0.25 / best global | 0.25 | 7/177 | 21 | 170 | 3.95% | 6.83% |
| Pooled optimal | 0.15 | 17/177 | 56 | 160 | 9.60% | 13.60% |
| Crack override / classwise F1 | 0.10 | 24/177 | 115 | 153 | 13.56% | 15.19% |

The 0.10 crack setting gains 17 crack TP versus 0.25 but adds
94 crack FP. All three distinct crack points are nondominated
among the five tested policies for this checkpoint/resolution
(maximize TP and minimize FP). Nondominance is not a claim about
all possible thresholds, architectures or deployment costs.

| Day 30 / 480px policy | Overall TP | Overall FP | Overall FN | Pooled F1 | Macro F1 |
|-----------------------|-----------:|-----------:|-----------:|----------:|---------:|
| Fixed / best global | 493 | 564 | 1,251 | 35.20% | 43.13% |
| Crack override | 510 | 658 | 1,234 | 35.03% | 44.52% |
| Classwise F1 | 615 | 1,176 | 1,129 | 34.79% | 48.63% |
| Pooled optimal | 525 | 640 | 1,219 | 36.09% | 47.56% |

The pooled policy and macro policy pursue different objectives.
Classwise F1 has higher weak recall, at the cost of many
additional FP. The analysis supports testing new feature-scale
or localization improvements rather than assuming additional
confidence tuning alone will resolve all failures.

### Reproduce the Day 33 audit

Run from the project root with the existing Python 3.11 virtual
environment and complete Day 32 verification and historical reports.

```powershell
python scripts/analyze_weak_class_localization.py --dry-run
python scripts/analyze_weak_class_localization.py
python scripts/visualize_weak_class_localization.py --dry-run
python scripts/visualize_weak_class_localization.py
```

The analysis dry run verifies inputs and constructs the summaries
in memory without writing reports. The full run saves a new local
report directory. Use `--run-dir` on the analysis script to select
the actual full Day 32 verification directory (not a smoke run);
optional `--plan-dir`, `--day31-dir` and `--day26-dir` override
source paths. If a Day 33 output already exists, the analysis uses
a timestamp-suffixed directory. The visualizer's `--run-dir`
selects the resulting Day 33 directory. The visualization dry
run checks sources and reconstructed rows without making charts.
The full visualization writes twelve PNGs without modifying reports.

### Generated local reports and visualizations

Default output:
`data/processed/evaluation/day33_weak_class_localization/`.

| Report | Data rows | Purpose |
|--------|----------:|---------|
| `class_failure_breakdown.csv` | 240 | Eight class/group summaries per case; exclusive events and counts |
| `weak_geometry_failure_breakdown.csv` | 480 | Four weak groups x four exclusive geometry strata per case |
| `assigned_pair_overlap_summary.csv` | 960 | Four assigned-event types x eight class/groups per case |
| `assigned_gt_prediction_matrix.csv` | 1,260 | Six GT classes x seven assigned-class/unpaired columns per case |
| `policy_fp_recall_tradeoff.csv` | 30 | One TP/FP comparison and nondominance status per case |
| `weak_failure_event_transitions.csv` | 2,400 | Six model/resolution cases x four alternatives x four weak groups x 25 event pairs |
| `weak_object_policy_patterns.csv` | 8,436 | 1,406 unique weak GT per model/resolution x six cases |
| `weak_policy_pattern_summary.csv` | 120 | Six cases x four weak groups x five geometry selections |
| **Total CSV data rows** | **13,926** | Eight CSVs, excluding headers |
| `experiment_settings.json` | One JSON record | Source and report hashes, settings and limitations |

All eight CSV SHA256 hashes and every reconstructed CSV row
matched in the visualization preflight and full run. The saved
charts are:

- `day30_480_weak_failure_partition.png`
- `weak_false_negative_composition.png`
- `day30_480_weak_geometry_recall.png`
- `day30_480_persistent_geometry.png`
- `day30_480_assigned_pair_overlap.png`
- `day30_480_assigned_class_matrix.png`
- `day30_480_crack_fp_recall_tradeoff.png`
- `pooled_tp_fp_tradeoff.png`
- `persistent_weak_policy_patterns.png`
- `day30_480_crack_event_transitions.png`
- `day30_480_weak_event_transitions.png`
- `day30_480_persistent_weak_summary.png`

The 12 PNGs were generated and reviewed. The table counts refer
to repeated records of the same validation annotations, not
13,926 distinct labels. Both scripts and all visualizations
completed successfully on the local CPU workflow. No checkpoint,
confidence vector, label, source report or test split was changed.
Generated reports, charts, datasets and weights remain local
artifacts excluded from project Git tracking.

### Conclusions and limitations

Day 33 does not claim a new AP or mAP improvement. The historical
Day 30 AP comparison still identifies Day 20 / 480px as the
overall validation mAP50-95 leader (34.0500%), Day 30 / 320px
as the crack AP50-95 leader (2.3005%), and Day 30 / 480px as the
weak-class mean AP50-95 leader (6.4912%). Day 32's F1 leaders
remain unchanged.

The remaining weak-class failure burden is substantial, even
after class-specific cutoff selection. Confidence tuning has
produced some additional matches but cannot establish whether
persistent misses are caused by insufficient resolution, feature
learning, annotation ambiguity, suppression, localization or
several factors together. A controlled higher-resolution
inference comparison was proposed at the end of Day 33;
Day 34 subsequently completed that comparison. Retain the 13 unresolved Day 28 annotations
for independent expert review. Preserve the original dataset
and reserved test split until the final protocol is frozen.
The same validation images were used for prior policy selection;
these are not independent test or statistical significance results.
No production inspection policy is promoted.

---

## Day 34 - Controlled Higher-Resolution Inference and Paired Failure Analysis

### Objective and controlled protocol

Day 33 documented persistent weak-class misses. Day 34 tests whether
inference at 640px, instead of 480px, can recover these annotations
without retraining, relabeling or changing the previously verified
confidence policies. It changes inference resolution, not training
resolution. It deliberately does not optimize the policies at 640px.

| Item | Day 34 setting |
|---|---|
| Checkpoints | Day 20, Day 25, Day 30 YOLO11n best checkpoints |
| Inference sizes | 480, 640 pixels |
| Training input size | 480 pixels for the three retained checkpoints |
| Device | CPU |
| Dataset | Original validation, 810 images / 1,744 unique annotations |
| Classes | Dent, scratch, crack, glass shatter, lamp broken, tire flat |
| Weak classes | Dent 501; scratch 728; crack 177; total 1,406 |
| Other validation GT | Glass shatter 135; lamp broken 141; tire flat 62 |
| Confidence floor | 0.01 at initial inference |
| NMS IoU | 0.70 |
| Maximum detections | 300 |
| Same-class match IoU | 0.50 |
| Lower diagnostic overlap cutoff | 0.10 |
| Geometry groups | Fixed nominal 480px projected geometry |
| Confidence policies | Five Day 32 verified 480px vectors per checkpoint, unchanged at both resolutions |
| Logical model / resolution / policy cases | 30 |
| Distinct model / resolution / policy vectors | 28 (14 per resolution) |
| Full inference calls | 4,860 (3 x 2 x 810) |
| Distinct full rematches | 22,680 (28 x 810) |
| Repeated GT-event records | 52,320 (30 x 1,744) |
| Reserved test | Not evaluated |
| Training, thresholds, labels, weights | Unchanged |

All original dataset splits remain 2,816 training images / 6,211 labels,
810 validation images / 1,744 labels and 374 reserved test images /
785 labels. Fixed class gates are applied to the retained post-NMS
detections, not to discarded proposal candidates. The same
one-to-one matching and diagnostic event partition from the Day 32
verification are used at both sizes. Correct matches require the
same class and match IoU >= 0.50. The lower overlap cutoff is for
diagnostic assignment, not an alternative true-positive criterion.

### Historical reproducibility and audit identity

The preflight revalidates the Day 33 full audit (eight verified
reports, 13,926 data rows, all six optimizer certificates and 1,134
historical Day 32 count checks), checkpoint SHA256 values,
validation path/label identities and archived confidence vectors.

The full comparison first evaluates 480px and requires:

- 630/630 archived count checks (15 logical policies x 42 checks).
- 26,160/26,160 per-annotation/policy event checks (15 x 1,744).
- Original class and geometry identities and GT thresholds match.
- Zero differences before evaluating 640px.

Both baseline checks matched exactly. This verifies count agreement
and assigned GT-event identities, not bitwise identity of all raw
prediction scores or box coordinates. It also preserves the archived
Day 33 persistent-failure baseline. The 5-image smoke test completed
successfully before the full evaluation; it was kept separate.

### Locked confidence vectors

The column order is dent, scratch, crack, glass shatter, lamp broken,
tire flat. Each checkpoint's vector is applied unchanged at both
sizes. Names such as pooled optimal refer to the exact finite-grid
optimum selected on 480px in Day 32, not a new 640px optimum.

| Checkpoint | Policy | Dent | Scratch | Crack | Glass | Lamp | Tire |
|---|---|---:|---:|---:|---:|---:|---:|
| Day 20 | Fixed 0.25 | .25 | .25 | .25 | .25 | .25 | .25 |
| Day 20 | Best global | .20 | .20 | .20 | .20 | .20 | .20 |
| Day 20 | Crack override | .20 | .20 | .05 | .20 | .20 | .20 |
| Day 20 | Classwise F1 | .10 | .20 | .05 | .75 | .50 | .50 |
| Day 20 | Pooled optimal | .15 | .20 | .15 | .25 | .25 | .25 |
| Day 25 | Fixed 0.25 | .25 | .25 | .25 | .25 | .25 | .25 |
| Day 25 | Best global | .20 | .20 | .20 | .20 | .20 | .20 |
| Day 25 | Crack override | .20 | .20 | .01 | .20 | .20 | .20 |
| Day 25 | Classwise F1 | .10 | .20 | .01 | .65 | .15 | .50 |
| Day 25 | Pooled optimal | .15 | .25 | .10 | .65 | .15 | .35 |
| Day 30 | Fixed 0.25 | .25 | .25 | .25 | .25 | .25 | .25 |
| Day 30 | Best global | .25 | .25 | .25 | .25 | .25 | .25 |
| Day 30 | Crack override | .25 | .25 | .10 | .25 | .25 | .25 |
| Day 30 | Classwise F1 | .10 | .15 | .10 | .65 | .25 | .50 |
| Day 30 | Pooled optimal | .25 | .20 | .15 | .50 | .25 | .50 |

Day 30 fixed and best-global vectors are identical at both resolutions;
their logical rows are retained, but each is rematched only once per
image and resolution. No threshold search takes place.

### Full locked-policy validation results

| Checkpoint | Locked policy | Pooled F1 480 | Pooled F1 640 | Delta (pp) | Macro F1 480 | Macro F1 640 | Delta (pp) | Crack F1 480 | Crack F1 640 | Delta TP | Delta FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Day 20 | Fixed 0.25 | 33.48% | 31.36% | -2.11 | 41.40% | 35.97% | -5.43 | 0.00% | 3.30% | +11 | +247 |
| Day 20 | Best global | 33.60% | 30.94% | -2.65 | 40.58% | 35.17% | -5.41 | 0.00% | 5.38% | +10 | +316 |
| Day 20 | Crack override | 33.06% | 30.61% | -2.44 | 41.64% | 35.76% | -5.88 | 6.38% | 8.96% | +8 | +296 |
| Day 20 | Classwise F1 | 33.05% | 30.76% | -2.30 | 45.86% | 42.60% | -3.26 | 6.38% | 8.96% | -1 | +227 |
| Day 20 | Pooled optimal | 34.63% | 31.21% | -3.43 | 43.14% | 36.82% | -6.32 | 2.19% | 5.24% | -7 | +300 |
| Day 25 | Fixed 0.25 | 33.03% | 29.86% | -3.17 | 39.98% | 33.45% | -6.54 | 0.00% | 0.00% | -15 | +209 |
| Day 25 | Best global | 33.33% | 29.31% | -4.02 | 39.74% | 32.59% | -7.15 | 0.00% | 1.12% | -21 | +289 |
| Day 25 | Crack override | 29.78% | 26.61% | -3.17 | 41.03% | 33.78% | -7.26 | 7.75% | 8.23% | -20 | +292 |
| Day 25 | Classwise F1 | 30.89% | 27.87% | -3.03 | 45.45% | 39.91% | -5.53 | 7.75% | 8.23% | -29 | +218 |
| Day 25 | Pooled optimal | 34.65% | 30.95% | -3.70 | 43.68% | 37.69% | -5.99 | 1.10% | 1.10% | -36 | +146 |
| Day 30 | Fixed 0.25 | 35.20% | 31.51% | -3.69 | 43.13% | 37.00% | -6.13 | 6.83% | 8.45% | -9 | +280 |
| Day 30 | Best global | 35.20% | 31.51% | -3.69 | 43.13% | 37.00% | -6.13 | 6.83% | 8.45% | -9 | +280 |
| Day 30 | Crack override | 35.03% | 31.26% | -3.76 | 44.52% | 37.82% | -6.70 | 15.19% | 13.38% | -14 | +275 |
| Day 30 | Classwise F1 | 34.79% | 29.82% | -4.97 | 48.63% | 40.47% | -8.16 | 15.19% | 13.38% | -27 | +435 |
| Day 30 | Pooled optimal | 36.09% | 31.54% | -4.55 | 47.56% | 40.21% | -7.36 | 13.60% | 14.12% | -29 | +265 |

Deltas are 640px minus 480px, calculated from unrounded report metrics;
minor differences from subtracting displayed two-decimal values are
rounding effects. These F1 values use matched detections at IoU 0.50,
not Ultralytics AP or mAP. The 15 comparisons are logical policy cases,
not 15 statistically independent trials.

All 15 pooled and macro F1 comparisons regress; all 15 FP counts
increase; TP falls in 12 comparisons. At 640px the highest tested
pooled F1 is Day 30 pooled optimal (31.54%), the highest macro F1 is
Day 20 classwise F1 (42.60%), and the highest crack F1 is Day 30
pooled optimal (14.12%). At 480px their respective leaders are
Day 30 pooled optimal (36.09%), Day 30 classwise F1 (48.63%), and
Day 30 crack override / classwise F1 (15.19%).

### Day 30 pooled-optimal candidate comparison

| Metric | 480px | 640px |
|---|---:|---:|
| TP | 525 | 496 |
| FP | 640 | 905 |
| FN | 1,219 | 1,248 |
| Precision | 45.06% | 35.40% |
| Recall | 30.10% | 28.44% |
| Pooled F1 | 36.09% | 31.54% |
| Macro F1 | 47.56% | 40.21% |
| Crack TP | 17 | 18 |
| Crack FP | 56 | 60 |
| Crack recall | 9.60% | 10.17% |
| Crack F1 | 13.60% | 14.12% |

FP rises 265 (+41.41% relative to 480px); TN counts are not used.
The improvement in a single class does not compensate for the
overall degradation. Other Day 30 policy FP changes range from
+275 to +435 (excluding the +265 pooled optimum). The largest
FP increase is classwise F1 (+435), with -27 TP.

### Per-class F1 changes (Day 30, percentage points)

| Policy | Dent | Scratch | Crack | Glass shatter | Lamp broken | Tire flat |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 0.25 | -3.32 | -0.02 | +1.62 | -19.26 | -5.79 | -9.99 |
| Best global | -3.32 | -0.02 | +1.62 | -19.26 | -5.79 | -9.99 |
| Crack override | -3.32 | -0.02 | -1.81 | -19.26 | -5.79 | -9.99 |
| Classwise F1 | -3.44 | -1.33 | -1.81 | -25.85 | -5.79 | -10.74 |
| Pooled optimal | -3.32 | -0.75 | +0.52 | -24.05 | -5.79 | -10.74 |

Glass shatter shows the largest regression for each Day 30 policy.
The crack-specific trade-off changes with the policy: fixed/global
matches rise from 7 to 9 (FP 21 to 27); pooled-optimal matches rise
from 17 to 18 (FP 56 to 60); crack override/classwise matches fall
from 24 to 21 (FP 115 to 116). Best observed crack F1 is still 15.19%
at 480px under the two crack-F1-leading policies.

### Paired same-policy detection gains and losses

| Day 30 policy | Weak 480-only | Weak 640-only | Weak net | Crack 480-only | Crack 640-only | Crack net |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 0.25 | 68 | 76 | +8 | 5 | 7 | +2 |
| Best global | 68 | 76 | +8 | 5 | 7 | +2 |
| Crack override | 73 | 76 | +3 | 10 | 7 | -3 |
| Classwise F1 | 82 | 97 | +15 | 10 | 7 | -3 |
| Pooled optimal | 67 | 74 | +7 | 6 | 7 | +1 |

The classwise policy retained 281 correct weak matches at both sizes,
lost 82 and gained 97, changing from 363/1,406 to 378/1,406.
Pooled optimal retained 201, lost 67 and gained 74, changing from
268/1,406 to 275/1,406. Under pooled optimal, 55 previously
unpaired missed GT and 19 previously paired diagnostic errors became
correct matches, but other previously correct annotations ceased
to match. There were 767 weak annotations unpaired at both sizes
for this policy (587 for classwise F1).

### Persistent weak-class failures across the five policies

| Class | GT | Never matched 480 | Never matched 640 | Lost (480 only) | Recovered (640 only) | Net coverage |
|---|---:|---:|---:|---:|---:|---:|
| Dent | 501 | 366 (73.05%) | 365 (72.85%) | 31 | 32 | +1 |
| Scratch | 728 | 524 (71.98%) | 507 (69.64%) | 41 | 58 | +17 |
| Crack | 177 | 153 (86.44%) | 156 (88.14%) | 10 | 7 | -3 |
| Weak classes | 1,406 | 1,043 (74.18%) | 1,028 (73.12%) | 82 | 97 | +15 |

These Day 30 counts define never matched as no correct assignment
under any of the five policies at that resolution. Recovered means
matched by at least one policy at 640px but none at 480px; lost means
the reverse. This union is a retrospective diagnostic, not an
ensemble or the performance of a single operating point.
Counts of persistent missed/unpaired GT are narrower than never
correctly matched; they must not be conflated.

### Weak-class geometry recall (Day 30)

Geometry categories are mutually exclusive and use the same nominal
480px projection at both inference sizes: small area < 1,024 px^2;
thin shorter side < 16px. The denominators are unchanged; n=0 means
undefined recall, not zero recall. Values below are correct matches
over ground-truth counts.

| Policy | Class | Size | Small + thin | Small only | Thin only | Neither |
|---|---|---:|---:|---:|---:|---:|
| Classwise F1 | Dent | 480 | 0/10 | 0/16 | n=0 | 135/475 |
| Classwise F1 | Dent | 640 | 0/10 | 1/16 | n=0 | 135/475 |
| Classwise F1 | Scratch | 480 | 0/13 | 0/19 | 0/6 | 204/690 |
| Classwise F1 | Scratch | 640 | 0/13 | 1/19 | 0/6 | 220/690 |
| Classwise F1 | Crack | 480 | 3/52 | 2/23 | 0/3 | 19/99 |
| Classwise F1 | Crack | 640 | 4/52 | 3/23 | 0/3 | 14/99 |
| Pooled optimal | Dent | 480 | 0/10 | 0/16 | n=0 | 83/475 |
| Pooled optimal | Dent | 640 | 0/10 | 0/16 | n=0 | 75/475 |
| Pooled optimal | Scratch | 480 | 0/13 | 0/19 | 0/6 | 168/690 |
| Pooled optimal | Scratch | 640 | 0/13 | 0/19 | 0/6 | 182/690 |
| Pooled optimal | Crack | 480 | 2/52 | 2/23 | 0/3 | 13/99 |
| Pooled optimal | Crack | 640 | 3/52 | 3/23 | 0/3 | 12/99 |

Classwise F1 small-or-thin recall increases from 5/142 to 9/142
(3.52% to 6.34%), whereas pooled optimal increases from 4/142 to
6/142 (2.82% to 4.23%). Thin-only crack count is just three;
no dent is thin-only. Pooled-optimal small/thin dents and scratches
remain entirely undetected. The observed geometry association is
descriptive; size alone is not established as the cause of misses.

### Diagnostic error-count changes (Day 30)

| Policy | Classification | Localization | Class + location | Extra overlap | Unmatched prediction | Missed GT |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 0.25 | +9 | +21 | +19 | +61 | +170 | -40 |
| Best global | +9 | +21 | +19 | +61 | +170 | -40 |
| Crack override | +10 | +21 | +15 | +56 | +173 | -32 |
| Classwise F1 | +23 | +30 | +20 | +47 | +315 | -46 |
| Pooled optimal | +7 | +32 | +19 | +42 | +165 | -29 |

Unmatched predictions are the largest increase in each policy.
For the pooled optimum the FP increase is +7 +32 +19 +42 +165
= +265. The three paired error types also contribute to FN:
+7 +32 +19 -29 = +29 FN. A reduction in unpaired missed GT
is insufficient to establish improved recall when paired
classification/localization errors increase. These event categories
are assigned by the existing diagnostic matcher.

### CPU prediction wall time

| Checkpoint | 480 mean (ms) | 640 mean (ms) | 480 median (ms) | 640 median (ms) |
|---|---:|---:|---:|---:|
| Day 20 | 128.9913 | 162.5273 | 110.4133 | 148.2877 |
| Day 25 | 149.2844 | 159.5054 | 145.6213 | 149.1849 |
| Day 30 | 125.8931 | 150.1387 | 113.7487 | 144.5646 |

First prediction calls are excluded from the 809-call mean and median
for each checkpoint/resolution. Day 30 mean increases about 19.26%
and median 27.09%. The measured wall times include image I/O,
preprocessing, inference and postprocessing; they exclude matching
and model construction. They are not comparable to earlier pure
CPU forward-pass metrics. 480px was evaluated first; cache, CPU
temperature and background activity may affect the comparison.

### Reproduction commands

```powershell
python scripts/compare_higher_resolution_inference.py --dry-run
python scripts/compare_higher_resolution_inference.py --limit 5
python scripts/compare_higher_resolution_inference.py
python scripts/visualize_higher_resolution_inference.py --dry-run
python scripts/visualize_higher_resolution_inference.py
```

The comparison accepts `--day33-dir` to select the actual full Day 33
audit directory (which identifies the Day 32 verification inputs).
Use only full reports for visualization; `--run-dir` selects the actual
full Day 34 output directory if a timestamp suffix was used. The smoke
test uses the first five sorted validation images, creates a separate
`day34_higher_resolution_inference_smoke/` directory, performs 30
prediction calls and 140 distinct rematches, and does not compare
its subset with full baseline counts. Full runs preserve existing
outputs by selecting timestamp-suffixed directories if necessary.
Visualization dry runs write no charts; repeat chart generation
preserves prior chart directories. Neither visualization mode
performs inference or training.

### Local reports and statistical visualizations

The full output directory is
`data/processed/evaluation/day34_higher_resolution_inference/`.
The dry-run visualizer verified all 18 CSV SHA256 hashes and all
67,734 data rows, reconstructed 11 derived reports and two
baseline-check reports, and rechecked direct count and metric
accounting. Raw direct prediction and timing observations were
hash- and consistency-checked, not regenerated by visualization.

| CSV report | Data rows |
|---|---:|
| resolution_effect.csv | 15 |
| per_class_resolution_effect.csv | 90 |
| resolution_error_effect.csv | 105 |
| weak_geometry_failure_breakdown.csv | 480 |
| paired_resolution_summary.csv | 120 |
| paired_geometry_summary.csv | 240 |
| weak_resolution_event_transitions.csv | 1,500 |
| crack_resolution_transitions.csv | 2,655 |
| weak_persistent_resolution_patterns.csv | 4,218 |
| weak_persistent_resolution_summary.csv | 60 |
| prediction_timing_summary.csv | 6 |
| policy_comparison.csv | 30 |
| per_class_policy_comparison.csv | 180 |
| policy_error_types.csv | 210 |
| ground_truth_resolution_details.csv | 52,320 |
| image_prediction_timings.csv | 4,860 |
| baseline_count_check.csv | 630 |
| baseline_gt_event_check.csv | 15 |
| Total | 67,734 |

Additional provenance and settings: `experiment_settings.json`.
All 14 visualization files in `charts/` were generated and reviewed:

- `pooled_f1_resolution.png`
- `macro_f1_resolution.png`
- `crack_f1_resolution.png`
- `f1_resolution_delta.png`
- `tp_fp_resolution_delta.png`
- `day30_per_class_f1_delta.png`
- `day30_crack_fp_recall.png`
- `day30_weak_geometry_recall.png`
- `day30_paired_detection_changes.png`
- `persistent_weak_failures.png`
- `day30_any_policy_coverage.png`
- `day30_weak_event_transitions.png`
- `day30_error_type_delta.png`
- `prediction_wall_time.png`

The number of rows is not the number of distinct images or annotations.
The 52,320 GT detail rows repeatedly record the same 1,744 annotations
across 30 logical cases. Data files, model weights and generated
evaluation artifacts remain local, in accordance with the existing
repository privacy and Git-tracking policy.

### Conclusions and limitations

Retain Day 30 / 480px with the pooled-optimal confidence vector
as the strongest observed pooled-F1 research candidate (36.09%).
Retain Day 30 / 480px classwise F1 for macro F1 (48.63%) and
crack override / classwise F1 for crack F1 (15.19%). Day 20 / 480px
remains the historical overall mAP50-95 leader (34.0500%),
and Day 30 / 480px the historical weak-class mean AP50-95 leader
(6.4912%). No new AP/mAP measurement occurred on Day 34.

Higher-resolution inference with locked policies generated more
false positives and lower overall F1, despite selected weak-class
recoveries. The comparison does not establish that 640px is
intrinsically inferior or rule out reoptimized thresholds or
different training/resolution settings. No statistical significance
claim, independent test result, expert annotation correction or
production threshold promotion is made. The same validation images
were reused for threshold selection and evaluation. The reserved
test set remains untouched. Weak-class detection, false-positive
control, annotation review and independent evaluation remain
important work before deployment.

---

## Current Experimental Model

| Property | Best overall validation mAP50-95 configuration |
|----------|-----------------------------------------------|
| Architecture | YOLO11n |
| Checkpoint | Day 20 cpu_pilot_480_20pct_6epochs_scale01 best.pt |
| Training fraction | 20% |
| Training epochs | 6 |
| Scale augmentation | 0.1 |
| Training / evaluation resolution | 480 / 480 |
| Precision | 44.58% |
| Recall | 42.77% |
| mAP50 | 43.62% |
| mAP50-95 | 34.05% |
| Weak-class mean AP50-95 | 5.1501% |
| Inference time | 71.51 ms/image (Day 30 repeat; CPU forward pass) |
| Custom categories | 6 |
| Status | Experimental candidate |

Checkpoint location:

```text
data/processed/training/cpu_pilot_480_20pct_6epochs_scale01/weights/best.pt
```

The Day 18 checkpoint evaluated at 480px remains a higher-precision
reference (65.33% precision; 33.89% validation mAP50-95).
Day 20 at 320px reached 30.0148% mAP50-95 and 4.2210% weak-class
mean AP50-95. All earlier checkpoints are retained.

Day 21 identified Day 20 at 480px and confidence 0.20 as the
leading experimental diagnostic configuration (33.60% pooled F1,
17.14% weak-class recall). Day 18 at 480px and confidence 0.20
remains the historical comparison point (30.28% pooled F1,
13.16% weak-class recall). At 320px, Day 20's best tested F1 was
29.57% at confidence 0.15. These diagnostic metrics are not mAP
or verified production thresholds. The experimental models are not
reliable for autonomous inspection.

Days 23 and 24 were training-data audit and subset selection only.
Day 25 produced a separate checkpoint, with the highest weak-class
mean AP50-95 in the Day 25 comparison (5.9339% at 480px) but lower overall
mAP50-95 (31.5857% at 480px). Day 20 remains the overall baseline.
Day 26 re-evaluated the fixed-confidence diagnostics. In that comparison
Day 20 at 480px and confidence 0.20 led tested pooled F1
(33.60%); Day 25 at that same setting achieved 33.33% pooled F1
and 18.92% weak-class recall. Both checkpoints remain experimental.

Days 27 and 28 analyzed training annotations, and Day 29 created a
training subset only. Day 30 trained and evaluated a new checkpoint.

The primary hypothesis was that a training subset enriched in
crack annotations could improve weak-class learning without enlarging
the image budget. Day 30 supports this direction in one matched
pilot: crack AP50-95 is higher than both historical checkpoints at
both sizes. At 480px, compared with Day 25, crack AP rises from
0.5779% to 2.1853% (+1.6074 pp); this is a large relative improvement
from a very low baseline, not reliable crack detection.

At 480px the Day 30 weak-class mean is 6.4912% (+0.5573 pp versus
Day 25 and +1.3411 pp versus Day 20), and recall is 49.76%.
However, precision declines from Day 25's 60.51% to 44.34%;
Day 20's overall mAP50-95 remains 0.3350 pp higher than Day 30
at 480px. Day 30 also sacrifices glass-shatter and tire-flat AP
relative to Day 20 at both sizes. At 320px the overall improvement
over Day 20 is only 0.0243 pp. These effects are descriptive,
not statistically significant claims.

Retain Day 20 / 480px as the leading overall AP baseline.
Retain Day 30 / 320px for crack AP and Day 30 / 480px for weak-class,
recall and mAP50 research. Day 25 remains a separate high-precision
comparison checkpoint. Day 20 / 480px / confidence 0.20 (33.60%
pooled F1) led the previous Day 26 comparison; Day 31 subsequently
identified Day 30 / 480px as the best tested pooled F1 (35.20% at
0.25) and best tested crack F1 (15.19% at 0.10).
All models remain experimental.

Day 32 now identifies three different policy objectives for the same
Day 30 / 480px checkpoint: pooled-optimal F1 36.09%, classwise macro
F1 48.63%, and best crack F1 15.19% (two tied policies). No model
or application policy is promoted; Day 20 / 480px still leads overall
mAP50-95. See the Day 32 tables for the threshold vectors and counts.

Day 33 reuses these Day 32 policies and adds failure diagnostics;
it does not replace the previous AP or F1 leaders. In Day 30 /
480px, 74.18% of weak GT never correctly match under the five
tested policies. No checkpoint or threshold is promoted.

Day 34 verifies that the locked Day 30 / 480px pooled optimum
remains the strongest observed pooled-F1 setting. Its F1 falls
to 31.54% at 640px under the same vector; FP increases from
640 to 905. The historical overall AP leader and weak-class AP
leader are retained. Thresholds are research candidates, not
production defaults.

Day 30 candidate checkpoint location:

```text
data/processed/training/cpu_pilot_480_20pct_6epochs_scale01_crack_focused/weights/best.pt
```

## Evaluation Metrics

| Metric | Meaning |
|--------|---------|
| Precision | Proportion of predicted detections that match real annotations under the evaluation settings |
| Recall | Proportion of annotated objects that are detected under the evaluation settings |
| AP | Average precision for an individual damage category |
| mAP50 | Mean AP across categories at IoU 0.50 |
| mAP50-95 | Mean AP over categories and IoU thresholds from 0.50 to 0.95 |
| Inference time | Model forward-pass duration per image |
| Pooled F1 | Harmonic mean of pooled precision and recall at a fixed operating point |
| Macro F1 | Equal-weight mean of the six damage-class F1 scores |
| Crack F1 | F1 from crack-only TP, FP and FN counts |

IoU (Intersection over Union) measures the overlap
between a predicted bounding box and a ground truth
bounding box. Higher mAP generally indicates better
combined localization and classification performance.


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
| prepare_smoke_dataset.py | Generate reproducible small training and validation subsets |
| train_smoke_model.py | Verify the custom training pipeline |
| train_model.py | Execute a configurable training profile |
| compare_models.py | Evaluate saved checkpoints under common settings |
| analyze_class_balance.py | Analyze class distribution and imbalance |
| prepare_balanced_dataset.py | Create a class-aware training subset |
| analyze_bounding_boxes.py | Calculate box dimensions and resolution statistics |
| visualize_bounding_box_analysis.py | Generate statistical charts |
| evaluate_input_resolution.py | Evaluate one checkpoint at several input sizes |
| analyze_detection_errors.py | Match detections to annotations and report diagnostic errors |
| visualize_detection_errors.py | Generate statistical charts from saved error reports |
| evaluate_confidence_thresholds.py | Compare fixed-confidence operating points on validation data |
| visualize_confidence_thresholds.py | Generate five confidence diagnostic charts |
| compare_training_resolutions.py | Compare two checkpoints at two evaluation sizes |
| visualize_training_resolutions.py | Generate five controlled training resolution charts |
| compare_training_coverage.py | Compare 10% and 20% checkpoints at both evaluation sizes |
| visualize_training_coverage.py | Generate five controlled training coverage charts |
| compare_training_duration.py | Compare 3- and 6-epoch checkpoints at both evaluation sizes |
| visualize_training_duration.py | Generate seven duration, epoch metric and loss charts |
| compare_detection_diagnostics.py | Compare two checkpoints, two evaluation sizes and twelve confidence thresholds |
| visualize_detection_diagnostics.py | Validate reports and generate seven diagnostic charts |
| compare_scale_augmentation.py | Compare scale 0.5 and 0.1 checkpoints at 320px and 480px |
| visualize_scale_augmentation.py | Generate seven augmentation and training-curve charts |
| compare_confidence_optimization.py | Compare Day 18 and Day 20 across confidence settings |
| visualize_confidence_optimization.py | Validate Day 21 reports and generate eight confidence optimization charts |
| analyze_weak_class_failures.py | Analyze confidence-dependent failures and projected GT geometry |
| visualize_weak_class_failures.py | Validate Day 22 reports and generate seven weak-class charts |
| audit_training_dataset.py | Audit original training paths, annotations and class coverage |
| visualize_training_dataset_audit.py | Validate Day 23 reports and generate seven representation charts |
| create_class_aware_subset.py | Optimize and verify a deterministic same-budget training manifest |
| visualize_class_aware_subset.py | Verify Day 24 reports and generate seven subset comparison charts |
| train_class_aware_model.py | Train the matched-budget Day 25 pilot from fresh pretrained weights |
| compare_class_aware_training.py | Compare Day 20 and Day 25 best checkpoints at 320px and 480px |
| visualize_class_aware_training.py | Verify comparison reports and generate seven evaluation and training charts |
| compare_class_aware_confidence.py | Compare Day 20 and Day 25 at matched confidence settings and geometry strata |
| visualize_class_aware_confidence.py | Verify Day 26 reports and generate twelve diagnostic charts |
| audit_crack_annotations.py | Read-only audit of crack geometry, overlap, subset coverage and review panels |
| visualize_crack_annotation_audit.py | Validate saved audit reports and completed provisional review; generate nine charts |
| prepare_crack_review_verification.py | Verify sources and generate seeded local review packet with export |
| analyze_crack_review_verification.py | Validate all decisions, analyze paired review status changes and generate nine reports |
| visualize_crack_review_verification.py | Reconcile reports with review exports and generate eight charts |
| create_crack_focused_subset.py | Select and verify a same-budget crack-enriched original training image manifest |
| visualize_crack_focused_subset.py | Reconcile Day 29 manifests, reports and objective trace; generate eight charts |
| train_crack_focused_model.py | Verify Day 29 manifest, train fresh matched YOLO11n and record integrity checks |
| compare_crack_focused_training.py | Evaluate three best checkpoints at two resolutions; check historical metrics |
| visualize_crack_focused_training.py | Verify Day 30 reports and epoch histories; generate eight statistical charts |
| compare_crack_focused_confidence.py | Run Day 31 matched confidence and geometry diagnostics; verify historical counts |
| visualize_crack_focused_confidence.py | Validate full Day 31 reports and generate fifteen diagnostic charts |
| optimize_class_specific_confidence.py | Reconstruct Day 31 counts, plan five confidence policies and certify exact finite-grid pooled F1 optimum |
| verify_class_specific_confidence.py | Directly filter and rematch each full policy, recheck sources and reconcile planned and historical counts |
| visualize_class_specific_confidence.py | Verify full policy results, optimizer certificates and paired counts; generate fifteen charts |
| analyze_weak_class_localization.py | Reconstruct GT failure events, geometry patterns, assigned overlaps and TP/FP trade-offs from verified Day 32 reports |
| visualize_weak_class_localization.py | Reverify source/report hashes and reconstructed rows; generate twelve audit charts |
| compare_higher_resolution_inference.py | Compare three saved checkpoints at 480px and 640px with the same locked 480px policies; verify archived baseline counts and GT events |
| visualize_higher_resolution_inference.py | Verify all report hashes, reconstruct tables and generate fourteen resolution comparison charts |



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

For NVIDIA GPU systems, a compatible CUDA-enabled PyTorch
build is required instead of the CPU build. The GPU
training profile remains untested.

The recorded CPU setup uses Python 3.11.9, PyTorch
2.16.0+cpu, TorchVision 0.29.2+cpu, Ultralytics 8.4.251
and Matplotlib 3.11.2. PyYAML is used by the YAML
configuration and dataset preparation scripts.

If PyTorch cannot import because of a Windows DLL issue,
verify that the required Microsoft Visual C++ x64 runtime
is installed, as in the Day 9 setup.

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

## Custom Training and Evaluation

Run the following commands from the repository root
with the virtual environment activated. Prepare the
local CarDD dataset first. The commands reproduce the
development experiments and may take time on CPU.

### Day 10 - Smoke Test

```powershell
python scripts/prepare_smoke_dataset.py
python scripts/train_smoke_model.py
```

Generated artifacts:

```text
data/datasets/yolo_smoke/data.yaml
data/processed/training/day10_smoke/
```

### Day 11 - CPU Pilot Training

```powershell
python scripts/train_model.py --profile cpu_pilot --dry-run
python scripts/train_model.py --profile cpu_pilot
```

The dry-run option validates the selected configuration
without starting training. Training settings are stored in
configs/training.yaml.

Generated artifacts:

```text
data/processed/training/cpu_pilot/
```

A gpu_full profile is configured for future training
on a compatible GPU. It has not been tested.

### Day 12 - Class-Aware Training

```powershell
python scripts/analyze_class_balance.py
python scripts/prepare_balanced_dataset.py
python scripts/train_model.py --profile balanced_cpu --dry-run
python scripts/train_model.py --profile balanced_cpu
```

Generated artifacts:

```text
data/datasets/yolo_balanced/data.yaml
data/processed/training/balanced_cpu/
data/processed/analysis/class_balance.csv
```

### Controlled Model Comparison

After generating the experimental checkpoints:

```powershell
python scripts/compare_models.py
```

The comparison uses common validation settings.
The reserved test split is not used.

### Day 13 - Bounding Box and Resolution Analysis

```powershell
python scripts/analyze_bounding_boxes.py
python scripts/visualize_bounding_box_analysis.py
python scripts/evaluate_input_resolution.py
```

The resolution evaluation requires the Day 11
CPU pilot checkpoint and the original YOLO validation split.

### Day 14 - Detection Error Analysis and Visualization

```powershell
python scripts/analyze_detection_errors.py --limit 10
python scripts/analyze_detection_errors.py
python scripts/visualize_detection_errors.py
```

The first command optionally checks the pipeline on ten
validation images. The second evaluates the full validation
split. The third generates charts from the saved full-run
CSV reports.

Existing run directories are preserved; repeated analysis
runs create timestamped directories. To visualize a
specific run, pass --run-dir with its actual path.

### Day 15 - Confidence Threshold Evaluation and Visualization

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

### Day 16 - Higher-Resolution Training and Comparison

```powershell
python scripts/train_model.py --profile cpu_pilot_480 --dry-run
python scripts/train_model.py --profile cpu_pilot_480
python scripts/compare_training_resolutions.py --dry-run
python scripts/compare_training_resolutions.py
python scripts/visualize_training_resolutions.py
```

The comparison dry run verifies the dataset, both
checkpoints and their saved training arguments.
The comparison itself performs four validation runs,
not additional training. Repeated training/evaluation runs
use new output directories; preserve the original experiment
folders. The comparison expects the original named checkpoint
folders. To plot a repeated comparison, specify its actual
run directory with --run-dir.

### Day 17 - Increased Training Dataset Coverage

```powershell
python scripts/train_model.py --profile cpu_pilot_480_20pct --dry-run
python scripts/train_model.py --profile cpu_pilot_480_20pct
python scripts/compare_training_coverage.py --dry-run
python scripts/compare_training_coverage.py
python scripts/visualize_training_coverage.py
```

Preserve the original named training runs. The comparison
expects the original Day 16 and Day 17 checkpoint folders.
Repeated evaluation runs use timestamped directories; pass
the actual directory to the visualizer using --run-dir.
No test-set evaluation is performed by these scripts.

### Day 18 - Extended Training Duration and Comparison

```powershell
python scripts/train_model.py --profile cpu_pilot_480_20pct_6epochs --dry-run
python scripts/train_model.py --profile cpu_pilot_480_20pct_6epochs
python scripts/compare_training_duration.py --dry-run
python scripts/compare_training_duration.py
python scripts/visualize_training_duration.py
```

Preserve the original named Day 17 and Day 18 training runs.
Repeated evaluations produce timestamped output directories;
use --run-dir with the visualizer for a nondefault evaluation
directory. No additional training or inference is performed
by the visualizer.

### Day 19 - Controlled Detection Diagnostics and Confidence Optimization

```powershell
python scripts/compare_detection_diagnostics.py --dry-run
python scripts/compare_detection_diagnostics.py --limit 10
python scripts/compare_detection_diagnostics.py
python scripts/visualize_detection_diagnostics.py
```

The dry run checks the named checkpoints, validation images and
label counts without running inference. The optional smoke test
writes a separate directory. The full comparison preserves earlier
runs; repeated runs use timestamped directories. Use --run-dir with
the visualizer to select a nondefault full evaluation directory.
The visualizer checks count reconciliation, report completeness and
the selected operating points before drawing charts.

### Day 20 - Reduced Scale Augmentation and Comparison

```powershell
python scripts/train_model.py --profile cpu_pilot_480_20pct_6epochs_scale01 --dry-run
python scripts/train_model.py --profile cpu_pilot_480_20pct_6epochs_scale01
python scripts/compare_scale_augmentation.py --dry-run
python scripts/compare_scale_augmentation.py
python scripts/visualize_scale_augmentation.py
```

Earlier training runs are preserved. Repeat evaluations use timestamped
directories; pass --run-dir to the visualizer when appropriate.
The visualizer reads existing reports and both training logs and performs
no training or inference.

### Day 21 - Confidence Optimization Visualization

```powershell
python scripts/visualize_confidence_optimization.py
```

Run after the full Day 21 evaluation. Use --run-dir to select
a different complete report directory. No additional inference
or model training is performed by this script.

### Day 22 - Weak-Class Failure Analysis and Visualization

```powershell
python scripts/analyze_weak_class_failures.py --dry-run
python scripts/analyze_weak_class_failures.py --limit 10
python scripts/analyze_weak_class_failures.py
python scripts/visualize_weak_class_failures.py
```

The optional smoke test uses the first ten sorted validation images
and writes a separate report directory. The full run preserves any
existing output directory by using a timestamped directory when needed.
Use --run-dir with the visualizer to select a different completed full
run; --baseline-dir selects a different compatible full Day 21 report
directory for analysis. The visualizer does not run inference or train
the model.

### Day 23 - Training Dataset Audit and Visualization

```powershell
python scripts/audit_training_dataset.py --dry-run
python scripts/audit_training_dataset.py
python scripts/visualize_training_dataset_audit.py --dry-run
python scripts/visualize_training_dataset_audit.py
```

The audit reconstructs candidate training paths and reads original training
image headers and labels. The visualizer validates audit reports without
inference or training; use --report-dir for a different report directory.
Dry runs create no reports or charts, respectively. The default full runs
write into the Day 23 output directory, so retain a copy of the original
reports before rerunning if historical results must be preserved.

### Day 24 - Class-Aware Subset Selection and Visualization

```powershell
python scripts/create_class_aware_subset.py --dry-run
python scripts/create_class_aware_subset.py
python scripts/visualize_class_aware_subset.py --dry-run
python scripts/visualize_class_aware_subset.py
```

Run after Day 23. The dry runs do not create files; the full visualizer
reads existing reports and creates seven charts without training
or inference. Preserve generated manifests and reports locally.

### Day 25 - Controlled Class-Aware Training and Evaluation

```powershell
python scripts/train_class_aware_model.py --dry-run
python scripts/train_class_aware_model.py
python scripts/compare_class_aware_training.py --dry-run
python scripts/compare_class_aware_training.py
python scripts/visualize_class_aware_training.py --dry-run
python scripts/visualize_class_aware_training.py
```

Run training only when a new run is intended; the training script
protects the existing run directory. The comparison can create a
suffixed output directory on repeat runs. The visualizer reads
completed comparison reports and the two training logs without new
inference or training. Dry runs perform checks without running the
corresponding training, evaluation or chart generation.

### Day 26 - Controlled Class-Aware Confidence Comparison

```powershell
python scripts/compare_class_aware_confidence.py --dry-run
python scripts/compare_class_aware_confidence.py
python scripts/visualize_class_aware_confidence.py --dry-run
python scripts/visualize_class_aware_confidence.py
```

Visualization uses saved reports; it performs no inference or retraining.

### Day 27 - Training Crack Annotation Audit and Visualization

```powershell
python scripts/audit_crack_annotations.py --dry-run
python scripts/audit_crack_annotations.py
# Save the completed review into the existing audit output directory.
python scripts/visualize_crack_annotation_audit.py --dry-run
python scripts/visualize_crack_annotation_audit.py
```

Run from the project root with the project's Python virtual environment
activated. The audit script uses the existing Day 23 dataset-audit helpers,
the original YOLO training dataset and the Day 24 relative-image manifest.
It requires the existing Pillow, PyYAML and Ultralytics environment.
The visualizer uses Matplotlib and NumPy. Dry runs validate inputs without
generating output files. Preserve the original audit directory and existing
charts before any rerun; the scripts refuse to overwrite their output.
The AI-assisted review decisions must be supplied separately; the audit
creates a blank template and does not assign semantic review statuses.

### Day 28 - Targeted Crack Review, Analysis and Visualization

```powershell
python scripts/prepare_crack_review_verification.py --dry-run
python scripts/prepare_crack_review_verification.py
# Open review.html, inspect the cases, and save/export all decisions.
# Save review_decisions.json beside review_manifest.csv and review_settings.json.
python scripts/analyze_crack_review_verification.py --dry-run
python scripts/analyze_crack_review_verification.py
python scripts/visualize_crack_review_verification.py --dry-run
python scripts/visualize_crack_review_verification.py
```

Run from the project root with the Python virtual environment activated.
The preparation and analysis scripts reuse the Day 23 and Day 27 audit
helpers; the visualization script uses Matplotlib and NumPy and reads
the saved review and reports rather than rescanning the images.
Preserve existing output directories before rerunning a generation
command; the scripts refuse to overwrite them. Dry runs validate data
without creating the corresponding packet, reports or charts. For an
existing completed packet, do not rerun preparation in place. Keep the
original Day 27 reports, the Day 28 manifest and exported decisions
together for reproducibility.

### Day 29 - Crack-Focused Subset Selection and Visualization

```powershell
python scripts/create_crack_focused_subset.py --dry-run
python scripts/create_crack_focused_subset.py
python scripts/visualize_crack_focused_subset.py --dry-run
python scripts/visualize_crack_focused_subset.py
```

Run from the project root with the existing Python virtual environment
activated. The selector reuses scripts/audit_training_dataset.py, the
installed Ultralytics loader, Pillow, PyYAML and NumPy. The visualizer
reuses the selection report functions and uses Matplotlib. Dry runs
perform the candidate computation or report validation without creating
the respective output. The real runs refuse to overwrite existing
output directories. Preserve the original verified manifests and
reports rather than rerunning in place.

### Day 30 - Controlled Crack-Focused Training and Evaluation

```powershell
python scripts/train_crack_focused_model.py --dry-run
python scripts/train_crack_focused_model.py
python scripts/compare_crack_focused_training.py --dry-run
python scripts/compare_crack_focused_training.py
python scripts/visualize_crack_focused_training.py --dry-run
python scripts/visualize_crack_focused_training.py
```

Run from the project root with the existing Python 3.11 virtual
environment activated. The training script requires the verified Day 29
manifest and the historical Day 20/25 training runs and reports; its
preflight refuses to overwrite an existing Day 30 training directory.
Commands are the completed workflow, not a request to retrain in place.
The comparison and visualizer write timestamp-suffixed directories if
their default output already exists. Use `--day25-dir` for a suffixed
Day 25 evaluation directory or `--run-dir` for a suffixed Day 30
evaluation directory when visualizing. Dry runs check inputs without
training, inference or chart creation respectively. Preserve earlier
reports, manifests and checkpoints.

### Day 31 - Controlled Crack-Focused Confidence Diagnostics

```powershell
python scripts/compare_crack_focused_confidence.py --dry-run
python scripts/compare_crack_focused_confidence.py --limit 5
python scripts/compare_crack_focused_confidence.py
python scripts/visualize_crack_focused_confidence.py --dry-run
python scripts/visualize_crack_focused_confidence.py
```

Run from the project root with the existing Python 3.11 virtual
environment activated. The comparison reuses Day 26's evaluator and
matcher, Day 30's checkpoint and dataset integrity checks and the
existing YOLO11n CPU environment. The five-image smoke run writes a
separate smoke directory and is not a full evaluation. Full comparison
runs write a timestamp-suffixed directory if the default exists.
Use `--day25-dir`, `--day26-dir` or `--day30-dir` if the associated
historical reports are stored in suffixed directories. Use `--run-dir`
to visualize a specific full Day 31 report directory. Dry runs verify
inputs without inference or chart creation. Preserve prior outputs.

### Day 32 - Class-Specific Confidence Policy Optimization and Verification

```powershell
python scripts/optimize_class_specific_confidence.py --dry-run
python scripts/optimize_class_specific_confidence.py
python scripts/verify_class_specific_confidence.py --dry-run
python scripts/verify_class_specific_confidence.py --limit 5
python scripts/verify_class_specific_confidence.py
python scripts/visualize_class_specific_confidence.py --dry-run
python scripts/visualize_class_specific_confidence.py
```

Use the project root and the existing Python 3.11 CPU environment.
Planning reads and verifies Day 31 reports, calculates policies and
writes a plan without model inference. Verification rederives the plan
and executes the full original validation evaluation. The five-image
smoke test is separate (30 fresh inference calls and 145 rematches);
its counts are not full validation counts. Smoke output is written to
`day32_class_specific_confidence_verification_smoke/`. The full
verification must pass before visualization. The three dry runs create
no reports or charts; they check inputs and settings.

The scripts preserve existing outputs by using timestamp-suffixed
directories if necessary. Pass `--plan-dir` to select the actual plan
when verifying; pass `--run-dir` and, if needed, `--plan-dir` or
`--day31-dir` to visualize a particular full verification. Historical
report directory overrides are available as documented by each script's
`--help`. Never use a smoke directory for the full visualizer.

### Day 33 - Weak-Class Localization Audit and Visualization

```powershell
python scripts/analyze_weak_class_localization.py --dry-run
python scripts/analyze_weak_class_localization.py
python scripts/visualize_weak_class_localization.py --dry-run
python scripts/visualize_weak_class_localization.py
```

Use full Day 32 verification reports, never smoke output.
Analysis `--run-dir` selects the Day 32 verification directory;
visualization `--run-dir` selects the actual Day 33 output
directory. Existing reports are not overwritten. No inference or
training takes place. See the Day 33 results section for details.

### Day 34 - Controlled Higher-Resolution Inference and Visualization

```powershell
python scripts/compare_higher_resolution_inference.py --dry-run
python scripts/compare_higher_resolution_inference.py --limit 5
python scripts/compare_higher_resolution_inference.py
python scripts/visualize_higher_resolution_inference.py --dry-run
python scripts/visualize_higher_resolution_inference.py
```

The comparison accepts `--day33-dir` to select the actual full Day 33
audit directory (which identifies the Day 32 verification inputs).
Use only full reports for visualization; `--run-dir` selects the actual
full Day 34 output directory if a timestamp suffix was used. The smoke
test uses the first five sorted validation images, creates a separate
`day34_higher_resolution_inference_smoke/` directory, performs 30
prediction calls and 140 distinct rematches, and does not compare
its subset with full baseline counts. Full runs preserve existing
outputs by selecting timestamp-suffixed directories if necessary.
Visualization dry runs write no charts; repeat chart generation
preserves prior chart directories. Neither visualization mode
performs inference or training.

### Generated Reports

```text
data/processed/analysis/
    class_balance.csv
    bounding_box_details.csv
    bounding_box_summary.csv
    bounding_box_resolution_comparison.png
    bounding_box_class_comparison.png
    bounding_box_area_distribution.png
data/processed/evaluation/
    model_comparison.csv
    per_class_comparison.csv
    resolution_comparison.csv
    resolution_per_class_comparison.csv
    day14_errors/
        diagnostic_settings.json
        overall_error_summary.csv
        per_class_error_summary.csv
        image_error_summary.csv
        detection_errors.csv
        error_examples/
        charts/
    day15_confidence/
        confidence_threshold_summary.csv
        per_class_confidence_summary.csv
        confidence_experiment_settings.json
        charts/
    day16_training_resolution/
        checkpoint_resolution_comparison.csv
        checkpoint_per_class_comparison.csv
        training_resolution_effect.csv
        experiment_settings.json
        validation_runs/
        charts/
            overall_metric_comparison.png
            per_class_ap_comparison.png
            weak_class_ap_comparison.png
            training_resolution_effect.png
            inference_time_comparison.png
    day17_training_coverage/
        checkpoint_coverage_comparison.csv
        checkpoint_per_class_comparison.csv
        training_coverage_effect.csv
        experiment_settings.json
        validation_runs/
        charts/
            overall_metric_comparison.png
            per_class_ap_comparison.png
            weak_class_ap_comparison.png
            training_coverage_effect.png
            inference_time_comparison.png
    day18_training_duration/
        checkpoint_duration_comparison.csv
        checkpoint_per_class_comparison.csv
        training_duration_effect.csv
        experiment_settings.json
        validation_runs/
        charts/
            overall_metric_comparison.png
            per_class_ap_comparison.png
            weak_class_ap_comparison.png
            training_duration_effect.png
            inference_time_comparison.png
            epoch_metric_comparison.png
            training_validation_loss.png
    day19_detection_diagnostics/
        checkpoint_threshold_comparison.csv
        per_class_threshold_comparison.csv
        error_type_comparison.csv
        fixed_threshold_comparison.csv
        fixed_threshold_effect.csv
        best_operating_points.csv
        fixed_threshold_error_events.csv
        experiment_settings.json
        error_examples/
        charts/
            confidence_threshold_metrics.png
            precision_recall_operating_points.png
            fixed_threshold_metrics.png
            fixed_threshold_detection_counts.png
            fixed_threshold_class_recall.png
            fixed_threshold_error_distribution.png
            best_operating_points.png
    day20_scale_augmentation/
        checkpoint_augmentation_comparison.csv
        checkpoint_per_class_comparison.csv
        scale_augmentation_effect.csv
        experiment_settings.json
        validation_runs/
        charts/
            overall_metric_comparison.png
            per_class_ap_comparison.png
            weak_class_ap_comparison.png
            scale_augmentation_effect.png
            inference_time_comparison.png
            epoch_metric_comparison.png
            training_validation_loss.png
    day21_confidence_optimization/
        checkpoint_threshold_comparison.csv
        per_class_threshold_comparison.csv
        error_type_comparison.csv
        fixed_threshold_comparison.csv
        fixed_threshold_effect.csv
        best_operating_points.csv
        experiment_settings.json
        charts/
            confidence_threshold_metrics.png
            precision_recall_operating_points.png
            fixed_threshold_metrics.png
            fixed_threshold_detection_counts.png
            fixed_threshold_class_recall.png
            fixed_threshold_error_distribution.png
            best_operating_points.png
            fixed_threshold_effect.png
    day22_weak_class_failures/
        ground_truth_details.csv
        size_stratified_recall.csv
        threshold_summary.csv
        per_class_threshold_summary.csv
        crack_threshold_transitions.csv
        experiment_settings.json
        crack_examples/
        charts/
            weak_class_confidence_recall.png
            crack_error_breakdown.png
            weak_class_area_recall.png
            weak_class_thin_recall.png
            crack_confidence_recovery.png
            crack_best_overlap_distribution.png
            crack_geometry_vs_detection.png
    day23_training_dataset_audit/
        group_summary.csv
        class_coverage.csv
        size_distribution.csv
        image_manifest.csv
        annotation_geometry.csv
        experiment_settings.json
        charts/
            class_annotation_coverage.png
            selected_vs_unselected_annotations.png
            class_annotation_composition.png
            class_image_and_annotation_coverage.png
            weak_class_geometry_coverage.png
            weak_vs_other_annotation_coverage.png
            sorted_order_annotation_accumulation.png
    day24_class_aware_subset/
        subset_summary.csv
        class_coverage.csv
        geometry_coverage.csv
        objective_features.csv
        image_selection.csv
        experiment_settings.json
        selected_images_relative.txt
        train_class_aware.txt
        data_class_aware.yaml
        charts/
            class_annotation_coverage.png
            class_image_coverage.png
            annotation_composition.png
            weak_vs_other_coverage.png
            weak_class_geometry_coverage.png
            representation_objective.png
            subset_image_overlap.png
    day25_class_aware_training/
        checkpoint_class_aware_comparison.csv
        checkpoint_per_class_comparison.csv
        class_aware_training_effect.csv
        historical_baseline_check.csv
        experiment_settings.json
        validation_runs/
        charts/
            overall_metric_comparison.png
            per_class_ap_comparison.png
            weak_class_ap_comparison.png
            class_aware_training_effect.png
            inference_time_comparison.png
            epoch_metric_comparison.png
            training_validation_loss.png
    day26_class_aware_confidence/
        checkpoint_threshold_comparison.csv
        per_class_threshold_comparison.csv
        error_type_comparison.csv
        fixed_threshold_comparison.csv
        fixed_threshold_effect.csv
        best_operating_points.csv
        ground_truth_details.csv
        size_stratified_recall.csv
        paired_weak_class_summary.csv
        crack_paired_transitions.csv
        historical_baseline_check.csv
        experiment_settings.json
        crack_examples/
        charts/
            confidence_threshold_metrics.png
            precision_recall_operating_points.png
            fixed_threshold_metrics.png
            fixed_threshold_detection_counts.png
            fixed_threshold_class_recall.png
            fixed_threshold_error_distribution.png
            best_operating_points.png
            fixed_threshold_effect.png
            weak_class_confidence_recall.png
            crack_confidence_tradeoff.png
            crack_paired_transitions.png
            weak_class_geometry_recall.png
    day27_crack_annotation_audit/
        crack_annotation_details.csv
        crack_image_summary.csv
        crack_geometry_summary.csv
        crack_quality_indicators.csv
        crack_cooccurrence.csv
        experiment_settings.json
        review_template.csv
        review_completed.csv
        review_images/
            R001.jpg ... R048.jpg
        charts/
            crack_geometry_distribution.png
            crack_subset_coverage.png
            crack_geometry_subset_coverage.png
            crack_projected_geometry_scatter.png
            crack_quality_indicators.png
            crack_class_cooccurrence.png
            crack_visual_review_status.png
            crack_visual_review_by_geometry.png
            crack_indicators_vs_visual_review.png
    day28_crack_review_verification/
        review.html
        review_manifest.csv
        review_settings.json
        review_decisions.json
        analysis/
            analysis_report.md
            analysis_summary.json
            binary_transitions.csv
            decision_breakdown.csv
            geometry_breakdown.csv
            group_breakdown.csv
            harmonized_transitions.csv
            review_comparison.csv
            review_priority_queue.csv
        charts/
            crack_review_outcomes.png
            crack_review_by_group.png
            crack_review_by_geometry.png
            crack_binary_transitions.png
            crack_harmonized_transitions.png
            crack_review_agreement.png
            crack_expert_review_candidates.png
            crack_changed_decisions.png
    day29_crack_focused_subset/
        subset_summary.csv
        class_coverage.csv
        crack_geometry_coverage.csv
        image_selection.csv
        subset_overlap.csv
        optimization_trace.csv
        experiment_settings.json
        selected_images_relative.txt
        train_crack_focused.txt
        data_crack_focused.yaml
        charts/
            class_annotation_coverage.png
            class_image_coverage.png
            crack_subset_coverage.png
            crack_geometry_coverage.png
            annotation_composition.png
            annotation_change_vs_day24.png
            optimization_objective.png
            subset_image_overlap.png
    day30_crack_focused_training/
        checkpoint_crack_focused_comparison.csv
        checkpoint_per_class_comparison.csv
        crack_focused_training_effect.csv
        historical_baseline_check.csv
        experiment_settings.json
        charts/
            overall_metric_comparison.png
            per_class_ap_comparison.png
            weak_class_ap_comparison.png
            crack_ap_comparison.png
            crack_focused_training_effect.png
            inference_time_comparison.png
            epoch_metric_comparison.png
            training_validation_loss.png
    day31_crack_focused_confidence/
        checkpoint_threshold_comparison.csv
        per_class_threshold_comparison.csv
        error_type_comparison.csv
        fixed_threshold_comparison.csv
        fixed_threshold_effect.csv
        best_operating_points.csv
        best_crack_operating_points.csv
        size_stratified_recall.csv
        crack_geometry_recall.csv
        paired_weak_class_summary.csv
        three_model_match_patterns.csv
        ground_truth_details.csv
        crack_paired_transitions.csv
        historical_baseline_check.csv
        experiment_settings.json
        crack_examples/
        charts/
            pooled_f1_confidence.png
            precision_recall_confidence.png
            fixed_threshold_metrics.png
            fixed_threshold_counts.png
            best_pooled_operating_points.png
            best_crack_operating_points.png
            weak_and_crack_confidence_recall.png
            per_class_fixed_recall.png
            crack_confidence_tradeoff.png
            crack_recall_false_positive_tradeoff.png
            crack_geometry_recall.png
            crack_paired_transitions.png
            paired_weak_class_changes.png
            three_model_crack_match_patterns.png
            fixed_threshold_error_types.png
    day32_class_specific_confidence_plan/
        policy_comparison.csv
        per_class_policy_comparison.csv
        policy_effect_vs_best_global.csv
        pooled_optimizer_trace.csv
        experiment_settings.json
    day32_class_specific_confidence_verification/
        policy_comparison.csv
        per_class_policy_comparison.csv
        policy_error_types.csv
        policy_effect_vs_best_global.csv
        ground_truth_policy_details.csv
        crack_geometry_recall.csv
        paired_policy_summary.csv
        crack_policy_transitions.csv
        planned_count_check.csv
        global_error_check.csv
        experiment_settings.json
        charts/
            pooled_f1_policy_comparison.png
            macro_f1_policy_comparison.png
            crack_f1_policy_comparison.png
            class_specific_thresholds.png
            day30_policy_metrics.png
            day30_policy_counts.png
            day30_crack_tradeoff.png
            day30_per_class_f1.png
            day30_policy_effect.png
            day30_crack_geometry_recall.png
            day30_crack_paired_transitions.png
            day30_weak_class_paired_changes.png
            day30_policy_error_types.png
            pooled_optimizer_convergence.png
            direct_verification_reproducibility.png
    day33_weak_class_localization/
        class_failure_breakdown.csv
        weak_geometry_failure_breakdown.csv
        assigned_pair_overlap_summary.csv
        assigned_gt_prediction_matrix.csv
        policy_fp_recall_tradeoff.csv
        weak_failure_event_transitions.csv
        weak_object_policy_patterns.csv
        weak_policy_pattern_summary.csv
        experiment_settings.json
        charts/
            day30_480_weak_failure_partition.png
            weak_false_negative_composition.png
            day30_480_weak_geometry_recall.png
            day30_480_persistent_geometry.png
            day30_480_assigned_pair_overlap.png
            day30_480_assigned_class_matrix.png
            day30_480_crack_fp_recall_tradeoff.png
            pooled_tp_fp_tradeoff.png
            persistent_weak_policy_patterns.png
            day30_480_crack_event_transitions.png
            day30_480_weak_event_transitions.png
            day30_480_persistent_weak_summary.png
    day34_higher_resolution_inference/
        resolution_effect.csv
        per_class_resolution_effect.csv
        resolution_error_effect.csv
        weak_geometry_failure_breakdown.csv
        paired_resolution_summary.csv
        paired_geometry_summary.csv
        weak_resolution_event_transitions.csv
        crack_resolution_transitions.csv
        weak_persistent_resolution_patterns.csv
        weak_persistent_resolution_summary.csv
        prediction_timing_summary.csv
        policy_comparison.csv
        per_class_policy_comparison.csv
        policy_error_types.csv
        ground_truth_resolution_details.csv
        image_prediction_timings.csv
        baseline_count_check.csv
        baseline_gt_event_check.csv
        experiment_settings.json
        charts/
            pooled_f1_resolution.png
            macro_f1_resolution.png
            crack_f1_resolution.png
            f1_resolution_delta.png
            tp_fp_resolution_delta.png
            day30_per_class_f1_delta.png
            day30_crack_fp_recall.png
            day30_weak_geometry_recall.png
            day30_paired_detection_changes.png
            persistent_weak_failures.png
            day30_any_policy_coverage.png
            day30_weak_event_transitions.png
            day30_error_type_delta.png
            prediction_wall_time.png
```

Generated training outputs include model weights,
training configuration snapshots, results.csv, confusion
matrices, precision-recall curves and validation images.

The generated files are retained locally.

## Project Documentation

- [Dataset Documentation](docs/dataset.md) - Dataset preparation, class distribution and bounding box and crack annotation analysis from Day 1 to Day 34.
- [Model Documentation](docs/model.md) - Complete model development history through Day 34, experimental training, evaluation and current limitations.

## Upcoming Features

- Controlled small-damage training and evaluation experiments.
- Further operating-point investigation where useful.
- Further investigation of weak-class predictions.
- Small and thin damage detection improvement.
- Targeted weak-class training experiments guided by Day 22 diagnostics.
- Obtain independent expert review of the 13 unresolved Day 28 candidates,
  including clarification of crack-class and bounding-box criteria.
  Document any expert-confirmed corrections in a separate versioned
  training-only label copy; retain the original labels and splits.
- Use Day 34's locked-policy findings to guide the next controlled
  weak-class research experiment. Retain the Day 30 / 480px pooled
  optimum as the leading tested pooled-F1 reference and Day 20 /
  480px as the historical overall mAP50-95 reference. Prioritize
  reviewing extra unmatched predictions, localization errors and
  small/thin damage failures; consider training changes or a
  separately pre-specified 640px policy investigation only if
  warranted. Keep the original labels, weights and reserved test
  split untouched. Do not treat a validation-selected policy as
  deployment-ready.
- Further controlled augmentation experiments guided by Day 21 and Day 22 diagnostics.
- Further controlled training coverage and duration experiments.
- Use Day 19 diagnostic evidence to guide further controlled experiments.
- Increased training dataset coverage and duration.
- Full-dataset model training.
- Independent evaluation on the reserved test dataset.
- Damage severity estimation.
- Backend API development.
- Interactive inspection dashboard.
- Database integration.
- Automated service recommendations.
- PDF inspection report generation.

## Current Limitations

- Custom model training is experimental and currently
  uses small subsets and few epochs.
- The original pretrained model recognizes general
  COCO objects; the custom models use six damage classes.
- The best experimental model has low recall and weak
  overall validation mAP50-95.
- Detection of cracks, scratches and dents requires
  significant improvement.
- Day 14 diagnostics on the Day 11 checkpoint found only 195 correct matches
  among 1744 validation annotations at confidence 0.25
  and matching IoU 0.50.
- The Day 11 checkpoint overpredicted glass shatter and tire flat
  at the selected diagnostic thresholds.
- Day 15 threshold tuning on Day 11 reduced false positives but still
  achieved only 10.38% recall and 16.62% pooled F1 at the
  best tested operating point.
- Day 16 higher-resolution training improved mAP but
  absolute weak-class AP remains low. Only one seed/run
  per resolution was tested. Day 19 explored the current
  checkpoint's diagnostic confidence performance.
- Day 17 increased training coverage to 20% and improved
  validation mAP50-95, but weak-class AP was below 2%
  on average at that stage. Precision decreased and recall was limited.
  Only one run per fraction was tested; greater training
  coverage also increases training updates.
- Day 18 extended training to six epochs at 20% coverage.
  Overall validation mAP50-95 improved to 33.89%, but recall
  remains limited and weak-class mean AP50-95 is only 4.1185%
  at 480px. Precision and tire flat AP declined at that size
  compared with Day 17. Only one run per duration was tested;
  the learning-rate schedule and update count also changed.
  Declining validation losses do not prove absence of overfitting.
- Day 19 fixed-confidence diagnostics improved pooled F1,
  but at confidence 0.25 crack recall remained zero in all cases.
  At the best tested Day 18 / 480px pooled-F1 point (0.20),
  weak-class recall was only 13.16%. Operating points were
  selected using validation data; no independent test or
  production reliability has been established.
- Day 20 reduced scale augmentation to 0.1. At 480px, the
  best overall validation mAP50-95 rose slightly to 34.05%
  and weak-class mean AP50-95 reached 5.1501%, but precision
  fell from 65.33% to 44.58%. At 320px, overall AP fell.
  Glass shatter and lamp broken AP declined at both sizes.
  Crack AP50-95 remains only 1.196% at 480px. One run per
  setting is insufficient to establish robustness. Day 19
  confidence operating points were measured on Day 18; Day 21
  subsequently evaluated both Day 18 and Day 20. No independent
  test result is available.
- Day 21 confidence optimization improved pooled F1 at 480px,
  with a best tested value of 33.60% and weak-class recall of
  17.14% at confidence 0.20. At confidence 0.25, crack recall
  remained zero at 480px; lamp-broken and tire-flat recall fell.
  At 320px, fixed-confidence F1 declined. Validation threshold
  selection does not establish independent test performance or
  production reliability.
- Day 22 crack diagnostics found 30/177 correct matches at confidence
  0.01 with 1442 crack false positives (2.04% diagnostic precision);
  147/177 cracks were never correctly matched at any tested threshold.
  At confidence 0.25, 170/177 crack GTs were unpaired missed events,
  and seven were paired errors. None of the 84 thin weak-class GTs was
  correctly matched at that threshold. Larger cracks also failed,
  and low-confidence small-crack recall exceeded larger-crack recall.
  These are descriptive validation diagnostics of one checkpoint,
  not proof that damage size, confidence, or data representation
  causes the failure. They cannot establish production readiness.
- Full-dataset training and independent test evaluation
  remain pending.
- GPU training configuration remains untested.
- Bounding box area is not physical damage area or
  damage severity.
- Damage severity prediction is not implemented.
- Dataset classes have unequal distributions.
- Day 23 found nonuniform sorted-path pilot representation: all three
  weak classes had less than 20% annotation coverage, compared with
  30.40% pooled coverage of the other classes. This is based on a
  current on-disk reconstruction, not a saved historical manifest or
  effective augmented targets; the audit cannot establish causation.
- Day 24 achieved near-proportional training representation at the
  same image budget, but changed image composition and raw annotation
  totals. The heuristic is not proof of a globally optimal subset or
  improved detection; semantic label quality remains unverified.
  Day 25 completed controlled retraining and validation: weak-class
  mean AP increased but overall mAP50-95 decreased at both tested sizes.
  Independent test-set evaluation remains pending.
- Day 26 confirmed that improved weak-class representation and recall
  do not guarantee uniform detection gains. At 480px and confidence
  0.25, Day 25 weak-class recall was 16.29%, but aggregate pooled F1
  declined to 33.03%; lamp-broken recall fell to 41.13%.
  Day 25 detected no cracks at confidence 0.20 or 0.25, and no small
  or thin weak-class objects at 0.25 at either resolution. Lowering
  confidence recovered some cracks but retained many incorrect crack
  predictions. Validation tuning, one training run per subset and
  unverified semantic annotation quality limit the conclusions.
- Day 27's training-only audit measured projected box geometry and
  overlap, not detection performance or physical damage dimensions.
  The 48-annotation stratified visual review is AI-assisted and
  provisional; 14 samples need further inspection, not necessarily
  correction. The pooled 29.17% is not a full-dataset error rate.
  Indicators and co-occurrence are not proof of labeling mistakes or
  the causes of model failure. Independent human review and controlled
  follow-up experiments remain necessary.
- Day 28 reused a deliberately targeted 20-case sample from Day 27
  (14 priority, six comparison). Both phases are AI-assisted; the
  85% and 80% agreement measures do not establish independent reviewer
  reliability, correctness or detector accuracy. The 13/20 needing
  inspection are not confirmed errors or a full-dataset error estimate.
  Training label digest and subset manifest identity were verified;
  image bytes were not fingerprinted on Day 27. No corrections or
  new training/evaluation results were produced.
- Day 29 deliberately enriched the training subset for crack
  annotations, reaching 228/651 (35.02%) with 563 unique images.
  It retains all five Day 24 noncrack annotation counts, but 36
  images were replaced; instance composition, noncrack image
  coverage, annotation density and geometry can differ.
  The extra 98 crack annotations are existing labels, not newly
  annotated or expert-corrected labels. The 13 unresolved Day 28
  cases remain advisory and were not used to exclude or relabel
  images. The near-zero objective is not model loss or evidence
  of better detection, and the heuristic is not a globally
  optimality-certified solution. The thin-only stratum has only
  nine full-training instances. Day 29 itself did not train a
  model; Day 30 measured AP and Day 31 measured fixed-confidence
  behavior on validation. Generalization still requires independent
  testing.

- Day 30 is a single-seed, six-epoch pilot. A fixed image budget is
  not a fixed instance budget: 36 images changed relative to Day 25
  training and 98 additional existing crack labels were selected.
  Class counts, image context and geometry can affect learning;
  results do not isolate the causal effect of crack count or establish
  statistical significance. The Day 28 unresolved annotations were
  not expert-corrected.
- Crack AP50-95 remains very low (best 2.3005%); the weak-class mean
  is only 6.4912% at best. Day 30 improves crack AP at both resolutions
  but does not replace Day 20 as the overall mAP50-95 leader.
  Precision falls at both matched resolutions against Day 25;
  glass and tire AP remain below Day 20. AP is not fixed-confidence
  recall. Day 31 completed the matched Day 26 diagnostic protocol.
- Day 31 confidence tuning is descriptive validation-only work.
  The best tested pooled F1 (35.20%) and crack F1 (15.19%) use
  different thresholds and should not be conflated with AP or
  independent test results. Day 30 at 480px/confidence 0.10 matched
  only 24/177 cracks with 115 FP; at 0.01 it matched 72/177 with
  2,632 FP. Small/thin objects remain weak, and the thin-only
  validation stratum has just three cracks. Paired matches are
  descriptive, not statistical significance or a causal analysis.
  Day 32 subsequently verified combined class-specific policies.
- Day 32 class-specific threshold planning and rematching used the
  same original validation data to select and verify policies.
  Exact finite-grid optimality and 1,134 matching count checks
  establish agreement under the existing protocol, not independent
  generalization or an optimal continuous cutoff. Confidence is not
  calibrated probability; filtering only retained post-NMS detections
  cannot recover discarded predictions. F1 weights errors through
  its formula and is not a cost-based inspection safety guarantee.
- Day 30 / 480px pooled-optimal F1 rose from 35.20% to 36.09%, but
  incurred 76 extra FP. Crack recall remains 9.60% for the pooled
  optimum and 13.56% for the best crack F1 policies, which generated
  115 crack FP. At 320px, exact pooled optimization reduced crack
  F1 relative to the best global setting. Macro and pooled objectives
  favor different thresholds; no use in autonomous inspection is
  justified by these validation-only results. Independent validation
  of a locked policy, expert annotation review and model improvements
  remain necessary. Day 32 did not change labels, splits, weights,
  production thresholds or measured AP/mAP.
- Day 33's 1,043 never-correctly-matched weak objects and 732
  persistently unpaired GT events describe only the Day 30 / 480px
  checkpoint and the five verified policies. These are overlapping
  counts, not independent trials or an estimate of the full dataset's
  failure rate. Unpaired GT does not prove a model produced no
  proposal: a prediction can be below threshold, suppressed by NMS
  or unassigned under the diagnostic matching rules.
- Assigned GT-to-prediction matrices omit prediction-only false
  positives; diagonal entries include same-class localization
  errors. Stored pair overlaps are not the best proposal IoUs and
  cannot predict how many objects a different IoU criterion would
  recover. The observed geometry-recall gap is descriptive, not
  evidence that small size alone causes errors. Empty strata have
  undefined recall; the thin-only crack stratum contains three GT.
- Day 33 introduced no new inference, training, AP/mAP or independent
  test measurement. Thresholds, model weights, dataset splits and
  labels are unchanged. Repeat use of validation for selection
  limits generalization claims and leaves production readiness
  and independent test performance unverified.
- Day 34 compares only the locked 480px-selected policies at two
  inference sizes. The all-policy pooled-F1 and macro-F1 regressions
  at 640px do not rule out different thresholds, NMS settings or
  models trained for that resolution. Validation reuse prevents an
  independent generalization or statistical significance claim.
- Day 34's paired changes and any-policy coverage use the same
  annotations at both sizes. The union is a retrospective diagnostic,
  not an ensemble or deployable detector. Recovered and lost matches
  are not additive to separate independent runs. Geometry strata use
  nominal 480px projections, not physical damage dimensions.
- Day 34 sequential CPU prediction wall time includes image access,
  preprocessing, inference and postprocessing, excluding model
  construction, policy matching and the first prediction from the
  reported mean/median. The run order was 480px before 640px; cache,
  temperature and background load may affect timings.
- The original validation set is reused for model development.
  No independent test results, multi-seed uncertainty estimates,
  domain-shift study or production-readiness guarantees exist.
  Declining six-epoch losses do not prove absence of overfitting;
  single-run CPU forward-pass timings do not establish end-to-end
  deployment latency.

- Full independent annotation quality inspection remains pending.
- CPU-based training may be computationally slow.

## Reproducibility and Dataset Privacy

Dataset images, generated labels, model weights,
local outputs and virtual environments are excluded
from Git tracking.

Dataset usage and redistribution must comply with
the original CarDD licensing requirements.

Use the same dataset splits, configuration, checkpoint
and evaluation settings when comparing experiments.
The random seed helps reproducibility but does not
guarantee identical results across all hardware.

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

---

**AutoInspect AI - Day 34 / 90**

Developed by Chirag Shirodkar as an ongoing computer
science capstone project.
