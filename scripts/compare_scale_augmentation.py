"""Day 20: controlled comparison of scale augmentation (0.5 vs 0.1).

Evaluates both 480px-trained checkpoints at 320px and 480px on the
original CarDD validation split. No training or test evaluation is performed.
"""
import argparse
import csv
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/datasets/yolo/data.yaml"
VAL_IMAGES = DATASET.parent / "images/val"
VAL_LABELS = DATASET.parent / "labels/val"
TRAINING = ROOT / "data/processed/training"
OUTPUT = ROOT / "data/processed/evaluation/day20_scale_augmentation"

CLASSES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
EXPECTED_COUNTS = (501, 728, 177, 135, 141, 62)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CHECKPOINTS = [
    {"model": "Day 18", "profile": "cpu_pilot_480_20pct_6epochs", "training_resolution": 480, "training_fraction": 0.20, "training_epochs": 6, "scale_augmentation": 0.5},
    {"model": "Day 20", "profile": "cpu_pilot_480_20pct_6epochs_scale01", "training_resolution": 480, "training_fraction": 0.20, "training_epochs": 6, "scale_augmentation": 0.1},
]
EVAL_RESOLUTIONS = (320, 480)
SETTINGS = dict(split="val", device="cpu", batch=2, workers=0,
                conf=0.001, iou=0.70, max_det=300, rect=True,
                augment=False, plots=False, save_json=False,
                verbose=False, exist_ok=False)


def load_yaml(path):
    with path.open(encoding="utf-8-sig") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return data


def class_names(names):
    if isinstance(names, dict):
        mapping = {int(k): v for k, v in names.items()}
        if set(mapping) != set(range(len(CLASSES))):
            raise ValueError(f"Unexpected class IDs: {mapping}")
        names = [mapping[i] for i in range(len(CLASSES))]
    return tuple(str(n).lower().strip().replace("_", " ") for n in names)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_inputs():
    config = load_yaml(DATASET)
    if class_names(config["names"]) != CLASSES or int(config["nc"]) != len(CLASSES):
        raise ValueError("Dataset does not have the expected six CarDD classes.")
    dataset_root = Path(config["path"])
    if not dataset_root.is_absolute():
        raise ValueError("Expected the original absolute dataset root from Day 7.")
    if (dataset_root / config["train"]).resolve() != (DATASET.parent / "images/train").resolve():
        raise ValueError("Dataset YAML does not point to the original training images.")
    if (dataset_root / config["val"]).resolve() != VAL_IMAGES.resolve():
        raise ValueError("Dataset YAML does not point to the original validation images.")

    images = sorted(p for p in VAL_IMAGES.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    stems = {p.stem for p in images}
    if len(images) != len(stems) or len(images) != 810:
        raise ValueError(f"Expected 810 unique validation images, found {len(images)}.")
    labels = {p.stem: p for p in VAL_LABELS.glob("*.txt")}
    if set(labels) != stems:
        raise ValueError("Validation image and label stems do not match exactly.")
    counts = [0] * len(CLASSES)
    for stem in sorted(stems):
        for line in labels[stem].read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Expected YOLO detection label: {labels[stem]}")
            class_id = int(parts[0])
            if not 0 <= class_id < len(CLASSES):
                raise ValueError(f"Unexpected class ID in {labels[stem]}")
            counts[class_id] += 1
    if tuple(counts) != EXPECTED_COUNTS:
        raise ValueError(f"Unexpected validation annotations: {counts}")

    train_args = []
    for item in CHECKPOINTS:
        folder = TRAINING / item["profile"]
        path = folder / "weights/best.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        args = load_yaml(folder / "args.yaml")
        if int(args["imgsz"]) != item["training_resolution"]:
            raise ValueError(f"Unexpected training resolution for {item['profile']}")
        if args.get("name") != item["profile"]:
            raise ValueError(f"Unexpected training run name: {args.get('name')}")
        if Path(args["data"]).resolve() != DATASET.resolve():
            raise ValueError(f"Different training dataset: {args['data']}")
        if Path(args["model"]).resolve() != (ROOT / "yolo11n.pt").resolve():
            raise ValueError(f"Different starting weights: {args['model']}")
        for k, v in {"epochs": item["training_epochs"], "seed": 42, "fraction": item["training_fraction"], "batch": 2,
                     "device": "cpu", "mosaic": 0.0, "pretrained": True,
                     "amp": False, "workers": 0, "scale": item["scale_augmentation"]}.items():
            if args.get(k) != v:
                raise ValueError(f"Unexpected training argument {k}: {args.get(k)}")
        train_args.append(args)
    differences = {k: [train_args[0].get(k), train_args[1].get(k)]
                   for k in sorted(set(train_args[0]) | set(train_args[1]))
                   if (k not in train_args[0] or k not in train_args[1] or
                       train_args[0].get(k) != train_args[1].get(k))}
    extra = set(differences) - {"scale", "name", "save_dir"}
    if extra:
        raise ValueError(f"Other training settings differ: {sorted(extra)}")
    if set(differences) != {"scale", "name", "save_dir"}:
        raise ValueError(f"Expected only scale and output naming differences, got {differences}.")
    return differences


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
        a = next(r for r in overall if r["model"] == "Day 18" and r["evaluation_resolution"] == size)
        b = next(r for r in overall if r["model"] == "Day 20" and r["evaluation_resolution"] == size)
        for key in ("precision_percent", "recall_percent", "mAP50_percent",
                    "mAP50_95_percent", "weak_class_mean_AP50_95_percent"):
            rows.append(dict(evaluation_resolution=size, metric=key,
                             day18_percent=a[key], day20_percent=b[key],
                             change_percentage_points=round(b[key] - a[key], 6)))
        for c in CLASSES:
            a = next(r for r in classes if r["model"] == "Day 18"
                     and r["evaluation_resolution"] == size and r["category"] == c)
            b = next(r for r in classes if r["model"] == "Day 20"
                     and r["evaluation_resolution"] == size and r["category"] == c)
            key = "AP50_95_percent"
            rows.append(dict(evaluation_resolution=size, metric=c + "_AP50_95",
                             day18_percent=a[key], day20_percent=b[key],
                             change_percentage_points=round(b[key] - a[key], 6)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Verify inputs without inference.")
    args = parser.parse_args()
    differences = verify_inputs()
    print("===== DAY 20 CONTROLLED EVALUATION =====")
    print("Validation: 810 images, 1744 annotations, six classes")
    print("Training argument differences:", json.dumps(differences, indent=2))
    print("Evaluation settings:", SETTINGS)
    print("Scale augmentation: Day 18 = 0.5; Day 20 = 0.1; both trained for 6 epochs at 480px with 20% coverage.")
    print("Both checkpoints verified successfully!")
    if args.dry_run:
        print("Dry run completed successfully! No inference was performed.")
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
        checkpoints[item["model"]] = {"path": weight.relative_to(ROOT).as_posix(),
                                      "sha256": digest(weight),
                                      "training_fraction": item["training_fraction"],
                                      "training_resolution": item["training_resolution"],
                                      "training_epochs": item["training_epochs"],
                                      "scale_augmentation": item["scale_augmentation"]}
    overall, per_class = [], []
    start = time.perf_counter()
    for item in CHECKPOINTS:
        weight = ROOT / checkpoints[item["model"]]["path"]
        for size in EVAL_RESOLUTIONS:
            print(f"\nEvaluating {item['model']} (scale={item['scale_augmentation']}, {item['training_epochs']} epochs, {item['training_fraction']:.0%} coverage, {item['training_resolution']}px trained) at {size}px...")
            model = YOLO(str(weight))
            if class_names(model.names) != CLASSES:
                raise ValueError(f"Unexpected model classes: {model.names}")
            t0 = time.perf_counter()
            metrics = model.val(data=str(DATASET), imgsz=size,
                                project=str(run / "validation_runs"),
                                name=f"{item['profile']}_eval_{size}", **SETTINGS)
            row, rows = extract_metrics(metrics, item, size, time.perf_counter() - t0)
            overall.append(row)
            per_class.extend(rows)
            # Save progress after each successful evaluation.
            write_csv(run / "checkpoint_augmentation_comparison.csv", overall)
            write_csv(run / "checkpoint_per_class_comparison.csv", per_class)
            print(f"mAP50-95: {row['mAP50_95_percent']:.4f}% | "
                  f"Weak-class mean AP50-95: {row['weak_class_mean_AP50_95_percent']:.4f}%")
            del metrics, model
    if len(overall) != 4 or len(per_class) != 24:
        raise RuntimeError("Incomplete 2 x 2 scale augmentation comparison.")
    changes = summarize_training_effect(overall, per_class)
    write_csv(run / "scale_augmentation_effect.csv", changes)
    best = max(overall, key=lambda x: x["mAP50_95_percent"])
    metadata = dict(dataset=DATASET.relative_to(ROOT).as_posix(), split="val",
                    validation_images=810, annotations=1744, class_counts=dict(zip(CLASSES, EXPECTED_COUNTS)),
                    checkpoints=checkpoints, evaluation_resolutions=EVAL_RESOLUTIONS,
                    settings=SETTINGS, training_argument_differences=differences,
                    ultralytics_version=ultralytics.__version__, pytorch_version=str(torch.__version__),
                    elapsed_seconds=round(time.perf_counter() - start, 2),
                    best_by_validation_mAP50_95=best,
                    note="Validation comparisons, not independent test results. "
                         "Reported precision/recall are Ultralytics validation metrics, "
                         "not the pooled fixed-confidence diagnostics of Day 14-15. "
                         "The saved training arguments differ only in scale augmentation and output naming. "
                         "One run per scale value does not establish robustness across seeds.")
    (run / "experiment_settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\n===== CONTROLLED COMPARISON RESULTS =====")
    print(f"{'Model':<8} {'Scale':>6} {'Eval':>6} {'P %':>8} {'R %':>8} "
          f"{'mAP50 %':>9} {'mAP95 %':>9} {'Weak AP %':>10} {'ms/image':>10}")
    for r in overall:
        print(f"{r['model']:<8} {r['scale_augmentation']:>6.2f} {r['evaluation_resolution']:>6} "
              f"{r['precision_percent']:>8.2f} {r['recall_percent']:>8.2f} "
              f"{r['mAP50_percent']:>9.2f} {r['mAP50_95_percent']:>9.2f} "
              f"{r['weak_class_mean_AP50_95_percent']:>10.4f} {r['inference_ms']:>10.2f}")
    print(f"Best tested model by validation mAP50-95: {best['model']} "
          f"at {best['evaluation_resolution']}px: {best['mAP50_95_percent']:.2f}%")
    print(f"Total evaluation time: {metadata['elapsed_seconds']:.2f} seconds")
    print(f"Reports saved to: {run}")
    print("Controlled scale augmentation comparison completed successfully!")


if __name__ == "__main__":
    main()
