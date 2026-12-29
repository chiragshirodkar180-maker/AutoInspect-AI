"""Day 25: compare Day 20 vs Day 25 class-aware training at equal image budget.

Re-evaluate both best checkpoints on the unchanged original validation split
at 320 and 480 pixels, using the same validation settings as Day 20.
No training, test evaluation, checkpoint edits or report overwrites.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

# Use the existing Day 25 training script's exact manifest/label hash methods.
import train_class_aware_model as train

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/datasets/yolo/data.yaml"
TRAINING = ROOT / "data/processed/training"
EVALUATION = ROOT / "data/processed/evaluation"
OUTPUT = EVALUATION / "day25_class_aware_training"
HISTORICAL = EVALUATION / "day20_scale_augmentation"
DAY24 = EVALUATION / "day24_class_aware_subset"
CLASSES = train.NAMES
EXPECTED_COUNTS = train.VAL_COUNTS
CHECKPOINTS = [
    {"model": "Day 20", "profile": "cpu_pilot_480_20pct_6epochs_scale01",
     "training_resolution": 480, "training_fraction": 0.2, "training_epochs": 6,
     "scale_augmentation": 0.1, "subset": "sorted", "training_annotations": 1191},
    {"model": "Day 25", "profile": "cpu_pilot_480_20pct_6epochs_scale01_class_aware",
     "training_resolution": 480, "training_fraction": 1.0, "training_epochs": 6,
     "scale_augmentation": 0.1, "subset": "class_aware", "training_annotations": 1242},
]
EVAL_RESOLUTIONS = (320, 480)
# Intentionally identical to Day 20 compare_scale_augmentation.py.
SETTINGS = dict(split="val", device="cpu", batch=2, workers=0,
                conf=0.001, iou=0.70, max_det=300, rect=True,
                augment=False, plots=False, save_json=False,
                verbose=False, exist_ok=False)
# Repeated metrics may differ slightly. This is an absolute percentage-point
# tolerance for checking historical reproducibility, not a significance test.
BASELINE_TOLERANCE_PP = 0.02
OVERALL_KEYS = ("precision_percent", "recall_percent", "mAP50_percent",
                "mAP50_95_percent", "weak_class_mean_AP50_95_percent")
CLASS_KEYS = ("precision_percent", "recall_percent", "AP50_percent", "AP50_95_percent")
require = train.require
digest = train.sha_file


def class_names(names):
    if isinstance(names, dict):
        names = {int(k): v for k, v in names.items()}
        require(set(names) == set(range(len(CLASSES))), f"Unexpected class IDs: {names}")
        names = [names[i] for i in range(len(CLASSES))]
    return tuple(str(n).lower().strip().replace("_", " ") for n in names)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    require(path.is_file(), f"Missing report: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def val_paths_and_hashes():
    data = train.mapping(DATASET)
    train.validate_names(data)
    root = DATASET.parent.resolve()
    require(train.resolve(data.get("path"), DATASET.parent) == root,
            "Unexpected original dataset root")
    require(train.resolve(data.get("val"), root) == (root / "images/val").resolve(),
            "Original validation path has changed")
    require(train.resolve(data.get("train"), root) == (root / "images/train").resolve(),
            "Original training path has changed")
    images = (root / "images/val").resolve()
    labels = (root / "labels/val").resolve()
    paths = train.get_paths(images, 1.0)
    require(len(paths) == 810 and all(p.is_relative_to(images) for p in paths),
            "Unexpected validation paths or image count")
    counts, label_hash = train.label_summary(paths, images, labels)
    require(counts == EXPECTED_COUNTS, f"Validation counts differ: {counts}")
    return paths, train.digest_paths(paths, images), label_hash


def indexed(rows, per_class=False):
    result = {}
    for row in rows:
        if row["model"] != "Day 20":
            continue
        key = (int(row["evaluation_resolution"]),)
        if per_class:
            class_id = int(row["class_id"])
            require(0 <= class_id < len(CLASSES) and row["category"] == CLASSES[class_id],
                    "Historical category mapping differs")
            require(int(row["ground_truth"]) == EXPECTED_COUNTS[class_id],
                    "Historical class counts differ")
            key += (class_id,)
        else:
            require(int(row["validation_images"]) == 810 and int(row["annotations"]) == 1744,
                    "Historical validation totals differ")
        require(key not in result, f"Duplicate Day 20 comparison row: {key}")
        metrics = CLASS_KEYS if per_class else OVERALL_KEYS
        for field in metrics:
            value = float(row[field])
            require(math.isfinite(value) and 0 <= value <= 100,
                    f"Invalid historical or current metric: {field}={value}")
        result[key] = row
    expected = {(size, c) for size in EVAL_RESOLUTIONS for c in range(6)} if per_class else {(size,) for size in EVAL_RESOLUTIONS}
    require(set(result) == expected, "Missing or extra Day 20 baseline rows")
    return result


def verify_inputs():
    import torch
    import ultralytics
    require(ultralytics.__version__ == "8.4.251", "Ultralytics version changed")
    require(str(torch.__version__) == "2.16.0+cpu", "PyTorch version changed")
    old_dir, new_dir = [TRAINING / item["profile"] for item in CHECKPOINTS]
    old_args = train.mapping(old_dir / "args.yaml")
    new_args = train.mapping(new_dir / "args.yaml")
    for item, args in zip(CHECKPOINTS, (old_args, new_args)):
        expected = dict(train.EXPECTED, fraction=item["training_fraction"], name=item["profile"])
        for key, value in expected.items():
            require(key in args and args[key] == value,
                    f"{item['model']} unexpected argument {key}: {args.get(key)!r}")
        require(train.resolve(args.get("model"), ROOT) == (ROOT / "yolo11n.pt").resolve(),
                f"{item['model']} initial weights path differs")
        require(train.resolve(args.get("project"), ROOT) == TRAINING.resolve(), "Training project path differs")
        require(train.resolve(args.get("save_dir"), ROOT) == (TRAINING / item["profile"]).resolve(),
                "Training save directory differs")
        expected_data = DATASET if item["model"] == "Day 20" else DAY24 / "data_class_aware.yaml"
        require(train.resolve(args.get("data"), ROOT) == expected_data.resolve(), "Different training data")
    differences = train.saved_argument_changes(old_args, new_args, old_dir)
    require(set(differences) == {"data", "fraction", "name", "save_dir"},
            f"Unexpected saved argument differences: {differences}")

    report = read_json(new_dir / "day25_experiment_settings.json")
    expected_report = {
        "day": 25, "ultralytics_version": ultralytics.__version__, "torch_version": str(torch.__version__),
        "completed_epochs": 6, "actual_trainer_dataset_check": True,
        "training_images": 563, "training_class_counts": list(train.TRAIN_COUNTS),
        "validation_images": 810, "validation_class_counts": list(EXPECTED_COUNTS),
        "selected_manifest_sha256": train.TRAIN_DIGEST, "loader_file_sha256": train.LOADER_DIGEST,
        "baseline_reconstructed_manifest_sha256": train.BASE_DIGEST,
        "unexpected_saved_argument_differences": {},
        "checked_original_weights_and_baseline_args_unchanged": True,
    }
    for key, value in expected_report.items():
        require(report.get(key) == value, f"Day 25 training report mismatch: {key}")
    require(train.resolve(report.get("baseline_run"), ROOT) == old_dir.resolve() and
            train.resolve(report.get("output_run"), ROOT) == new_dir.resolve(), "Training report run paths differ")
    require(digest(old_dir / "args.yaml") == report["baseline_args_sha256"], "Baseline arguments hash changed")
    require(digest(ROOT / "yolo11n.pt") == report["initial_weights_sha256"], "Initial weights hash changed")
    require(digest(old_dir / "weights/best.pt") == report["baseline_best_sha256"], "Day 20 best.pt hash changed")
    require(digest(new_dir / "weights/best.pt") == report["new_best_sha256"], "Day 25 best.pt hash changed")
    require(digest(new_dir / "weights/last.pt") == report["new_last_sha256"], "Day 25 last.pt hash changed")
    require(train.sha_names(train.read_lines(DAY24 / "selected_images_relative.txt")) == train.TRAIN_DIGEST,
            "Day 24 selection identity changed")
    require(digest(DAY24 / "train_class_aware.txt") == train.LOADER_DIGEST, "Day 24 loader file changed")
    for item, directory in zip(CHECKPOINTS, (old_dir, new_dir)):
        rows = read_csv(directory / "results.csv")
        require(len(rows) == 6, f"{item['model']} expected six training epochs")
        require([int(float(next(v for k, v in row.items() if k.strip() == "epoch"))) for row in rows] == list(range(1,7)),
                f"{item['model']} training epoch sequence differs")

    paths, path_hash, label_hash = val_paths_and_hashes()
    require(path_hash == report["validation_manifest_sha256"] and label_hash == report["validation_label_sha256"],
            "Current validation paths/label bytes differ from the Day 25 training preflight")
    history = read_json(HISTORICAL / "experiment_settings.json")
    require(history.get("settings") == SETTINGS, "Historical Day 20 validation settings differ")
    require(history.get("ultralytics_version") == ultralytics.__version__ and
            str(history.get("pytorch_version")) == str(torch.__version__), "Historical evaluation software differs")
    require(history.get("checkpoints", {}).get("Day 20", {}).get("sha256") == report["baseline_best_sha256"],
            "Historical Day 20 evaluation checkpoint hash differs")
    old_overall = indexed(read_csv(HISTORICAL / "checkpoint_augmentation_comparison.csv"))
    old_classes = indexed(read_csv(HISTORICAL / "checkpoint_per_class_comparison.csv"), True)
    print("Verified Day 20 and Day 25 checkpoint SHA256 hashes and six completed epochs.")
    print("Verified saved training arguments: only data, fraction, name and save_dir differ.")
    print("Verified Day 24 manifest identity and current validation paths/label hash.")
    print("Historical Day 20 baseline report and evaluation settings: verified.")
    print("Original validation: 810 images, 1744 annotations.")
    return differences, report, paths, old_overall, old_classes


def percent(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1 + 1e-8:
        raise ValueError(f"Invalid metric value: {value}")
    return round(value * 100, 6)


def extract_metrics(metrics, item, size, seconds):
    """Use evaluated class indices, not the maps property (which can fill missing classes)."""
    box = metrics.box
    counts = tuple(int(v) for v in metrics.nt_per_class)
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Validator annotation totals differ: {counts}")
    indices = [int(i) for i in box.ap_class_index]
    if set(indices) != set(range(len(CLASSES))) or len(indices) != len(CLASSES):
        # A completely unsuccessful model may not return AP rows at all.
        if not indices and float(box.map) == 0 and float(box.map50) == 0:
            values = {i: (0, 0, 0, 0) for i in range(len(CLASSES))}
        else:
            raise ValueError(f"Unexpected AP class indices: {indices}")
    else:
        values = {class_id: box.class_result(row)
                  for row, class_id in enumerate(indices)}
    keys = ("precision_percent", "recall_percent", "AP50_percent", "AP50_95_percent")
    common = dict(model=item["model"], profile=item["profile"],
                  training_resolution=item["training_resolution"],
                  training_fraction=item["training_fraction"],
                  training_epochs=item["training_epochs"], scale_augmentation=item["scale_augmentation"],
                  training_images=563, original_training_coverage_percent=round(100*563/2816, 6),
                  subset=item["subset"], training_annotations=item["training_annotations"],
                  evaluation_resolution=size)
    rows = []
    for i, category in enumerate(CLASSES):
        rows.append(dict(**common, class_id=i, category=category,
                         ground_truth=counts[i],
                         **dict(zip(keys, [percent(x) for x in values[i]]))))
    overall = dict(**common, validation_images=810, annotations=sum(counts),
                   precision_percent=percent(box.mp), recall_percent=percent(box.mr),
                   mAP50_percent=percent(box.map50), mAP50_95_percent=percent(box.map),
                   weak_class_mean_AP50_95_percent=round(
                       sum(r["AP50_95_percent"] for r in rows[:3]) / 3, 6),
                   inference_ms=round(float(metrics.speed["inference"]), 4),
                   evaluation_seconds=round(seconds, 2))
    for a, b in (("mAP50_percent", "AP50_percent"), ("mAP50_95_percent", "AP50_95_percent")):
        if abs(overall[a] - sum(r[b] for r in rows) / len(rows)) > 0.0002:
            raise ValueError("Overall and per-class AP metrics disagree.")
    if not math.isfinite(overall["inference_ms"]) or overall["inference_ms"] < 0:
        raise ValueError("Invalid inference timing.")
    return overall, rows


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_training_effect(overall, classes):
    rows = []
    for size in EVAL_RESOLUTIONS:
        a = next(r for r in overall if r["model"] == "Day 20" and r["evaluation_resolution"] == size)
        b = next(r for r in overall if r["model"] == "Day 25" and r["evaluation_resolution"] == size)
        for key in ("precision_percent", "recall_percent", "mAP50_percent",
                    "mAP50_95_percent", "weak_class_mean_AP50_95_percent"):
            rows.append(dict(evaluation_resolution=size, metric=key,
                             day20_percent=a[key], day25_percent=b[key],
                             change_percentage_points=round(b[key] - a[key], 6)))
        for c in CLASSES:
            a = next(r for r in classes if r["model"] == "Day 20"
                     and r["evaluation_resolution"] == size and r["category"] == c)
            b = next(r for r in classes if r["model"] == "Day 25"
                     and r["evaluation_resolution"] == size and r["category"] == c)
            key = "AP50_95_percent"
            rows.append(dict(evaluation_resolution=size, metric=c + "_AP50_95",
                             day20_percent=a[key], day25_percent=b[key],
                             change_percentage_points=round(b[key] - a[key], 6)))
    return rows


def historical_check(overall, classes, old_overall, old_classes):
    checks = []
    for scope, new, old, fields in (
        ("overall", indexed(overall), old_overall, OVERALL_KEYS),
        ("class", indexed(classes, True), old_classes, CLASS_KEYS),
    ):
        for key in sorted(new):
            for field in fields:
                historical, repeated = float(old[key][field]), float(new[key][field])
                delta = repeated - historical
                checks.append(dict(scope=scope, evaluation_resolution=key[0],
                                   category=CLASSES[key[1]] if scope == "class" else "all",
                                   metric=field, historical_percent=historical,
                                   repeated_percent=repeated, difference_percentage_points=round(delta, 6),
                                   within_tolerance=abs(delta) <= BASELINE_TOLERANCE_PP + 1e-9))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs only, no inference or reports")
    args = parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 25 CLASS-AWARE CHECKPOINT COMPARISON =====")
    differences, training_report, validation_paths, old_overall, old_classes = verify_inputs()
    print("Training image budget: 563 for both checkpoints (19.9929% of original train).")
    print("Evaluation settings:", SETTINGS)
    print("Evaluation sizes: 320px and 480px, both checkpoints.")
    if args.dry_run:
        print("Dry run completed successfully! No inference performed or reports created.")
        return

    import ultralytics
    import torch
    from ultralytics import YOLO
    run = OUTPUT
    if run.exists():
        run = run.with_name(run.name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True, exist_ok=False)
    checkpoints = {}
    for item in CHECKPOINTS:
        weight = TRAINING / item["profile"] / "weights/best.pt"
        checkpoints[item["model"]] = dict(item, path=weight.relative_to(ROOT).as_posix(),
                                           sha256=digest(weight))
    all_overall, all_classes = [], []
    start = time.perf_counter()
    for item in CHECKPOINTS:
        weight = ROOT / checkpoints[item["model"]]["path"]
        for size in EVAL_RESOLUTIONS:
            print(f"\nEvaluating {item['model']} ({item['subset']}) at {size}px...")
            model = YOLO(str(weight))
            require(class_names(model.names) == CLASSES, f"Unexpected model classes: {model.names}")
            checked = {"validator": False}

            def verify_loaded_validation(validator):
                actual = [Path(p).resolve() for p in validator.dataloader.dataset.im_files]
                require(len(actual) == len(validation_paths) and set(actual) == set(validation_paths),
                        "Validator image set differs from verified preflight")
                checked["validator"] = True

            model.add_callback("on_val_end", verify_loaded_validation)
            t0 = time.perf_counter()
            metrics = model.val(data=str(DATASET), imgsz=size,
                                project=str(run / "validation_runs"),
                                name=f"{item['profile']}_eval_{size}", **SETTINGS)
            require(checked["validator"], "Actual validator image verification did not run")
            row, rows = extract_metrics(metrics, item, size, time.perf_counter() - t0)
            all_overall.append(row)
            all_classes.extend(rows)
            write_csv(run / "checkpoint_class_aware_comparison.csv", all_overall)
            write_csv(run / "checkpoint_per_class_comparison.csv", all_classes)
            print(f"mAP50-95: {row['mAP50_95_percent']:.4f}% | "
                  f"Weak-class mean AP50-95: {row['weak_class_mean_AP50_95_percent']:.4f}%")
            del model, metrics
    require(len(all_overall) == 4 and len(all_classes) == 24, "Incomplete 2 x 2 evaluation")
    changes = summarize_training_effect(all_overall, all_classes)
    require(len(changes) == 22, "Incomplete training effect summary")
    write_csv(run / "class_aware_training_effect.csv", changes)
    baseline = historical_check(all_overall, all_classes, old_overall, old_classes)
    require(len(baseline) == 58, "Incomplete historical baseline check")
    write_csv(run / "historical_baseline_check.csv", baseline)
    matched = all(row["within_tolerance"] for row in baseline)
    max_diff = max(abs(row["difference_percentage_points"]) for row in baseline)
    best = max(all_overall, key=lambda row: row["mAP50_95_percent"])
    for item in CHECKPOINTS:
        entry = checkpoints[item["model"]]
        require(digest(ROOT / entry["path"]) == entry["sha256"], "Checkpoint changed during evaluation")
    metadata = dict(day=25, dataset=DATASET.relative_to(ROOT).as_posix(), split="val",
                    validation_images=810, annotations=1744, class_counts=dict(zip(CLASSES, EXPECTED_COUNTS)),
                    validation_manifest_sha256=training_report["validation_manifest_sha256"],
                    validation_label_sha256=training_report["validation_label_sha256"],
                    selected_training_manifest_sha256=training_report["selected_manifest_sha256"],
                    checkpoints=checkpoints, evaluation_resolutions=EVAL_RESOLUTIONS,
                    settings=SETTINGS, training_argument_differences=differences,
                    ultralytics_version=ultralytics.__version__, pytorch_version=str(torch.__version__),
                    elapsed_seconds=round(time.perf_counter() - start, 2),
                    historical_baseline_match=matched, historical_baseline_tolerance_pp=BASELINE_TOLERANCE_PP,
                    historical_baseline_max_absolute_difference_pp=max_diff,
                    best_by_validation_mAP50_95=best,
                    note="One run per subset, identical image budget but different images and annotation counts. "
                         "Not independent test results, statistical significance or proof of causation. "
                         "Precision/recall are Ultralytics validation metrics, not fixed-confidence pooled diagnostics. "
                         "Inference time is CPU forward-pass time, not end-to-end latency.")
    (run / "experiment_settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\n===== CONTROLLED CHECKPOINT COMPARISON =====")
    print(f"{'Model':<8} {'Eval':>6} {'P %':>8} {'R %':>8} {'mAP50 %':>9} {'mAP95 %':>9} {'Weak AP %':>10} {'ms/image':>10}")
    for row in all_overall:
        print(f"{row['model']:<8} {row['evaluation_resolution']:>6} {row['precision_percent']:>8.2f} "
              f"{row['recall_percent']:>8.2f} {row['mAP50_percent']:>9.2f} {row['mAP50_95_percent']:>9.2f} "
              f"{row['weak_class_mean_AP50_95_percent']:>10.4f} {row['inference_ms']:>10.2f}")
    print("\n===== SAME-RESOLUTION EFFECT (DAY 25 MINUS DAY 20) =====")
    for row in changes:
        if row["metric"] in ("mAP50_95_percent", "weak_class_mean_AP50_95_percent", "dent_AP50_95",
                              "scratch_AP50_95", "crack_AP50_95"):
            print(f"{row['evaluation_resolution']}px | {row['metric']}: {row['change_percentage_points']:+.4f} pp")
    print(f"Historical Day 20 baseline check: {'match' if matched else 'DIFFERENCES FOUND'} "
          f"(max delta {max_diff:.6f} pp; tolerance {BASELINE_TOLERANCE_PP} pp)")
    if not matched:
        print("Historical reproduction differs; investigate before interpreting changes. Fresh comparison is preserved.")
    print(f"Best tested model by validation mAP50-95: {best['model']} / {best['evaluation_resolution']}px: {best['mAP50_95_percent']:.2f}%")
    print(f"Reports saved to: {run}")
    print("Controlled class-aware checkpoint comparison completed successfully!")


if __name__ == "__main__":
    main()
