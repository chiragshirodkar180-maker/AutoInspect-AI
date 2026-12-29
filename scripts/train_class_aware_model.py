"""AutoInspect AI - Day 25: controlled class-aware YOLO11n CPU training.

Read the original Day 20 args.yaml, verify the Day 24 manifest and reproduce
the training settings with only the data path, fraction and run name changed.
Dry run checks files and installed loader/configuration; no training or outputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/training/cpu_pilot_480_20pct_6epochs_scale01"
REPORT = ROOT / "data/processed/evaluation/day24_class_aware_subset"
PROJECT = ROOT / "data/processed/training"
RUN = "cpu_pilot_480_20pct_6epochs_scale01_class_aware"
NAMES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
BASE_COUNTS = (336, 383, 109, 143, 120, 100)
TRAIN_COUNTS = (361, 512, 130, 95, 99, 45)
VAL_COUNTS = (501, 728, 177, 135, 141, 62)
FULL_IMAGES, TRAIN_IMAGES, VAL_IMAGES = 2816, 563, 810
BASE_DIGEST = "0845a158acb7d68512aabacb2b51c4a6874ccfa8ae18a87ecd56342ef0b2a2db"
TRAIN_DIGEST = "3966c5ec40d51d4111867e2a62b8056a89047462a15dad5f37249f500ae447f6"
LOADER_DIGEST = "167503d383dcb5229548c195da2994913e376688be75f3e2f6a390f64f506828"
EXPECTED = {
    "task": "detect", "mode": "train", "epochs": 6, "imgsz": 480,
    "device": "cpu", "batch": 2, "workers": 0, "seed": 42,
    "fraction": 0.2, "scale": 0.1, "mosaic": 0.0, "amp": False,
    "cache": False, "deterministic": True, "pretrained": True,
    "resume": False, "exist_ok": False, "val": True, "split": "val",
    "patience": 5, "optimizer": "auto", "multi_scale": 0.0,
    "time": None, "save": True, "plots": True,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mapping(path):
    require(path.is_file(), f"Missing file: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    require(isinstance(data, dict), f"Invalid YAML mapping: {path}")
    return data


def sha_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def sha_names(names):
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def digest_paths(paths, root):
    return sha_names([p.relative_to(root).as_posix() for p in paths])


def resolve(value, parent):
    require(isinstance(value, str) and value.strip(), f"Invalid path: {value!r}")
    p = Path(value)
    return (p if p.is_absolute() else parent / p).resolve()


def validate_names(data):
    names = data.get("names")
    if isinstance(names, dict):
        names = {int(k): v for k, v in names.items()}
        require(set(names) == set(range(len(NAMES))), "Unexpected class IDs")
        result = tuple(names[i] for i in range(len(NAMES)))
    elif isinstance(names, list):
        result = tuple(names)
    else:
        raise ValueError("Missing dataset class names")
    require(data.get("nc") == 6 and result == NAMES, "Dataset class mapping differs")


def get_paths(source, fraction):
    # Same installed method used for Day 23/24, not a guessed file filter.
    from ultralytics.data.base import BaseDataset
    stub = SimpleNamespace(fraction=fraction, prefix="Day 25 preflight: ")
    paths = [Path(p).resolve() for p in BaseDataset.get_img_files(stub, str(source))]
    require(len(paths) == len(set(paths)), "Duplicate paths returned by loader")
    require(all(p.is_file() for p in paths), "An image is missing")
    return paths


def read_lines(path):
    require(path.is_file(), f"Missing manifest: {path}")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    require(all(line and line == line.strip() for line in lines),
            f"Unexpected blank or padded line: {path}")
    return lines


def label_summary(paths, images, labels):
    # Check the original YOLO detection label rows, without modifying them.
    counts = [0] * 6
    file_digest = hashlib.sha256()
    for img in sorted(paths, key=lambda p: p.relative_to(images).as_posix()):
        relative = img.relative_to(images)
        lab = (labels / relative.with_suffix(".txt")).resolve()
        require(lab.is_relative_to(labels) and lab.is_file(), f"Missing label: {lab}")
        raw = lab.read_bytes()
        file_digest.update(relative.as_posix().encode("utf-8") + b"\0")
        file_digest.update(hashlib.sha256(raw).digest())
        seen = set()
        for n, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            require(len(fields) == 5, f"{lab}:{n}: not a detection box")
            values = tuple(map(float, fields))
            require(all(math.isfinite(x) for x in values), f"{lab}:{n}: nonfinite value")
            c, x, y, w, h = values
            require(c.is_integer() and 0 <= c < 6, f"{lab}:{n}: invalid class")
            require(0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1,
                    f"{lab}:{n}: invalid normalized box")
            require(values not in seen, f"{lab}:{n}: duplicate label row")
            seen.add(values)
            counts[int(c)] += 1
    return tuple(counts), file_digest.hexdigest()


def preflight():
    import torch
    import ultralytics
    from ultralytics.cfg import get_cfg

    require(ultralytics.__version__ == "8.4.251",
            f"Expected Ultralytics 8.4.251, found {ultralytics.__version__}")
    require(torch.__version__ == "2.16.0+cpu",
            f"Expected CPU PyTorch 2.16.0+cpu, found {torch.__version__}")
    target = PROJECT / RUN
    require(not target.exists(), f"Output already exists: {target}. Preserve it; do not overwrite.")
    baseline_file = BASE / "args.yaml"
    baseline = mapping(baseline_file)
    for key, value in EXPECTED.items():
        require(key in baseline and baseline[key] == value,
                f"Unexpected Day 20 {key}: {baseline.get(key)!r}, expected {value!r}")
    require(baseline.get("name") == BASE.name, "Unexpected baseline run name")
    require(resolve(baseline.get("project"), ROOT) == PROJECT.resolve(), "Unexpected project path")
    require(resolve(baseline.get("save_dir"), ROOT) == BASE.resolve(), "Unexpected Day 20 save directory")
    initial = resolve(baseline.get("model"), ROOT)
    require(initial == (ROOT / "yolo11n.pt").resolve() and initial.is_file(),
            "Expected the original local yolo11n.pt pretrained checkpoint")
    best = BASE / "weights/best.pt"
    require(best.is_file(), "Day 20 best.pt is missing")

    old_yaml = resolve(baseline.get("data"), ROOT)
    require(old_yaml == (ROOT / "data/datasets/yolo/data.yaml").resolve(), "Unexpected Day 20 dataset")
    new_yaml = REPORT / "data_class_aware.yaml"
    old = mapping(old_yaml)
    new = mapping(new_yaml)
    validate_names(old)
    validate_names(new)
    dataset = (ROOT / "data/datasets/yolo").resolve()
    require(resolve(old.get("path"), old_yaml.parent) == dataset and
            resolve(new.get("path"), new_yaml.parent) == dataset, "Dataset roots differ")
    train_root = (dataset / "images/train").resolve()
    val_root = (dataset / "images/val").resolve()
    labels_train = (dataset / "labels/train").resolve()
    labels_val = (dataset / "labels/val").resolve()
    require(resolve(old.get("train"), dataset) == train_root, "Day 20 train path changed")
    require(resolve(old.get("val"), dataset) == val_root and
            resolve(new.get("val"), dataset) == val_root, "Validation paths differ")
    require(resolve(new.get("test"), dataset) == (dataset / "images/test").resolve(),
            "Day 24 reserved test path changed")
    if old.get("test") is not None:
        require(resolve(old["test"], dataset) == resolve(new["test"], dataset),
                "Reserved test path changed")
    manifest = (REPORT / "train_class_aware.txt").resolve()
    relative = REPORT / "selected_images_relative.txt"
    require(resolve(new.get("train"), dataset) == manifest,
            "Class-aware YAML does not reference the verified manifest")

    meta = json.loads((REPORT / "experiment_settings.json").read_text(encoding="utf-8-sig"))
    expected_meta = {"day": 24, "selected_images": TRAIN_IMAGES, "full_images": FULL_IMAGES,
                     "seed": 42, "ultralytics_version": ultralytics.__version__,
                     "selected_manifest_sha256": TRAIN_DIGEST,
                     "selected_loader_file_sha256": LOADER_DIGEST,
                     "day23_pilot_manifest_sha256": BASE_DIGEST, "loader_manifest_verified": True,
                     "recommended_training_fraction": 1.0}
    for key, value in expected_meta.items():
        require(meta.get(key) == value, f"Day 24 experiment setting changed: {key}")

    names = read_lines(relative)
    require(len(names) == TRAIN_IMAGES and len(set(names)) == TRAIN_IMAGES,
            "Selected relative manifest image count changed")
    require(sha_names(names) == TRAIN_DIGEST, "Day 24 relative manifest SHA256 mismatch")
    require(sha_file(manifest) == LOADER_DIGEST, "Day 24 loader file SHA256 mismatch")
    selected = [(train_root / n).resolve() for n in names]
    require(all(p.is_relative_to(train_root) and p.is_file() for p in selected),
            "Selected names refer outside TRAIN or to missing files")
    lines = read_lines(manifest)
    require(all(Path(line).is_absolute() for line in lines), "Loader manifest must use absolute paths")
    require([Path(line).resolve() for line in lines] == selected,
            "Loader manifest and relative manifest disagree")

    full = get_paths(train_root, 1.0)
    require(len(full) == FULL_IMAGES, "Original train image count differs")
    pilot = get_paths(train_root, 0.2)
    require(len(pilot) == TRAIN_IMAGES and pilot == full[:TRAIN_IMAGES] and
            digest_paths(pilot, train_root) == BASE_DIGEST,
            "Historical Day 20 reconstructed sorted subset differs")
    train = get_paths(manifest, 1.0)
    require(len(train) == TRAIN_IMAGES and set(train) == set(selected) and set(train) <= set(full),
            "Installed loader did not return exactly the verified Day 24 selection")
    val = get_paths(val_root, 1.0)
    require(len(val) == VAL_IMAGES and all(p.is_relative_to(val_root) for p in val),
            "Original validation image count or paths differ")
    require(not set(train) & set(val), "Training/validation path overlap")

    old_counts, old_label_digest = label_summary(pilot, train_root, labels_train)
    train_counts, train_label_digest = label_summary(train, train_root, labels_train)
    val_counts, val_label_digest = label_summary(val, val_root, labels_val)
    require(old_counts == BASE_COUNTS, f"Day 20 reconstructed class counts differ: {old_counts}")
    require(train_counts == TRAIN_COUNTS, f"Day 24 selected class counts differ: {train_counts}")
    require(val_counts == VAL_COUNTS, f"Validation class counts differ: {val_counts}")

    # The runtime-only save_dir must be recomputed. Model initialization is
    # supplied through YOLO(initial) instead of passing model as a kwarg.
    overrides = {key: value for key, value in baseline.items() if key not in ("save_dir", "model")}
    overrides.update(data=str(new_yaml), fraction=1.0, name=RUN)
    # Validate against this exact installation's supported config fields.
    get_cfg(overrides={**overrides, "model": str(initial)})
    info = {
        "day": 25, "baseline_run": str(BASE), "output_run": str(target),
        "ultralytics_version": ultralytics.__version__, "torch_version": str(torch.__version__),
        "baseline_args_sha256": sha_file(baseline_file),
        "initial_weights_sha256": sha_file(initial),
        "baseline_best_sha256": sha_file(best),
        "baseline_reconstructed_manifest_sha256": BASE_DIGEST,
        "selected_manifest_sha256": TRAIN_DIGEST,
        "loader_file_sha256": LOADER_DIGEST,
        "validation_manifest_sha256": digest_paths(val, val_root),
        "baseline_reconstructed_label_sha256": old_label_digest,
        "selected_label_sha256": train_label_digest,
        "validation_label_sha256": val_label_digest,
        "training_images": len(train), "training_class_counts": list(train_counts),
        "validation_images": len(val), "validation_class_counts": list(val_counts),
        "requested_changes": {key: {"baseline": baseline[key], "day25": overrides[key]}
                              for key in ("data", "fraction", "name")},
        "limitation": "Current paths and labels verified; historical image/weight byte identity not established.",
    }
    print(f"Ultralytics: {ultralytics.__version__} | PyTorch: {torch.__version__}")
    print("Day 20 reconstructed manifest and class counts: match")
    print("Day 24 relative manifest and loader SHA256 checks: match")
    print(f"Verified explicit training list: {len(train)} unique images, {sum(train_counts)} annotations")
    print(f"Verified original validation: {len(val)} images, {sum(val_counts)} annotations")
    print("Class counts (Day 20 -> Day 25):")
    for name, a, b in zip(NAMES, old_counts, train_counts):
        print(f"  {name:<14} {a:>4} -> {b:>4}")
    print("Requested training argument changes:")
    for k, change in info["requested_changes"].items():
        print(f"  {k}: {change['baseline']} -> {change['day25']}")
    print(f"Epochs: 6 | Image size: 480 | Batch: 2 | CPU | Seed: 42 | Scale: 0.1")
    print(f"Fresh pretrained weights: {initial}")
    print(f"Output directory: {target}")
    print("Installed training configuration check: passed")
    return baseline, overrides, initial, best, train, val, info


def loaded_counts(dataset):
    counts = [0] * 6
    for label in dataset.labels:
        for c in label["cls"].reshape(-1):
            c = float(c)
            require(c.is_integer() and 0 <= c < 6, "Unexpected loaded class ID")
            counts[int(c)] += 1
    return tuple(counts)


def saved_argument_changes(expected, saved, target):
    expected = dict(expected, save_dir=str(target))
    changes = {}
    for key in sorted(set(expected) | set(saved)):
        a, b = expected.get(key), saved.get(key)
        if key in ("project", "model", "data", "save_dir") and a is not None and b is not None:
            equal = resolve(str(a), ROOT) == resolve(str(b), ROOT)
        else:
            equal = key in expected and key in saved and a == b
        if not equal:
            changes[key] = {"expected": a, "saved": b}
    return changes


def train_model(baseline, overrides, initial, best, train, val, info):
    from ultralytics import YOLO

    target = (PROJECT / RUN).resolve()
    require(not target.exists(), f"Output directory appeared: {target}")
    model = YOLO(str(initial), task="detect")
    checked = {"train_start": False}

    def verify_actual_datasets(trainer):
        # This event runs after training/validation datasets are constructed,
        # before the first training epoch. Reject unexpected filtering/counts.
        for key, loader, paths, counts in (
            ("train", trainer.train_loader, train, TRAIN_COUNTS),
            ("val", trainer.test_loader, val, VAL_COUNTS),
        ):
            ds = loader.dataset
            actual = [Path(p).resolve() for p in ds.im_files]
            require(len(actual) == len(paths) and set(actual) == set(paths),
                    f"Actual {key} loader image set differs from preflight")
            require(loaded_counts(ds) == counts, f"Actual {key} annotation counts differ")
        require(Path(trainer.save_dir).resolve() == target,
                "Unexpected actual output directory")
        checked["train_start"] = True
        print("Actual trainer datasets verified: 563 train / 810 val images; class counts match.")

    model.add_callback("on_train_start", verify_actual_datasets)
    print("\nStarting fresh controlled Day 25 training...")
    model.train(**overrides)
    require(checked["train_start"], "Training-start dataset verification did not run")
    for filename in ("weights/best.pt", "weights/last.pt", "args.yaml", "results.csv"):
        path = target / filename
        require(path.is_file() and path.stat().st_size > 0, f"Missing/empty output: {path}")
    with (target / "results.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        epoch_key = next((k for k in reader.fieldnames or [] if k.strip() == "epoch"), None)
    require(epoch_key is not None and [int(float(row[epoch_key])) for row in rows] == list(range(1, 7)),
            "Expected six completed training epochs in results.csv")
    saved = mapping(target / "args.yaml")
    expected = dict(overrides, model=str(initial))
    diffs = saved_argument_changes(expected, saved, target)
    protected = (sha_file(BASE / "args.yaml") == info["baseline_args_sha256"] and
                 sha_file(initial) == info["initial_weights_sha256"] and
                 sha_file(best) == info["baseline_best_sha256"])
    info.update(actual_trainer_dataset_check=True, completed_epochs=len(rows),
                unexpected_saved_argument_differences=diffs,
                checked_original_weights_and_baseline_args_unchanged=protected,
                new_best_sha256=sha_file(target / "weights/best.pt"),
                new_last_sha256=sha_file(target / "weights/last.pt"))
    with (target / "day25_experiment_settings.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    require(protected, "Original weights or baseline args changed; stop and investigate")
    require(not diffs, f"Unexpected saved training argument differences: {diffs}")
    print("Saved training arguments match the controlled plan.")
    print(f"Best weights: {target / 'weights/best.pt'}")
    print(f"Last weights: {target / 'weights/last.pt'}")
    print("Day 25 controlled class-aware training completed successfully!")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Verify inputs only; no training or outputs")
    args = parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 25 CLASS-AWARE TRAINING =====")
    checked = preflight()
    if args.dry_run:
        print("Dry run completed successfully! No training performed and no run directory created.")
        return
    train_model(*checked)


if __name__ == "__main__":
    main()
