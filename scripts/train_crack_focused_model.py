"""AutoInspect AI - Day 30: controlled crack-focused YOLO11n CPU training.

Reuse the verified Day 29 image list and the recorded Day 25 training
configuration (fresh pretrained initialization). Only data and run naming
change relative to Day 25; fraction remains 1.0. Dry run performs preflight
checks without training or writing an experiment directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import train_class_aware_model as day25
import compare_class_aware_training as comparison
import create_crack_focused_subset as day29

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "data/processed/training"
BASE = PROJECT / "cpu_pilot_480_20pct_6epochs_scale01"
AWARE = PROJECT / "cpu_pilot_480_20pct_6epochs_scale01_class_aware"
REPORT = ROOT / "data/processed/evaluation/day29_crack_focused_subset"
RUN = "cpu_pilot_480_20pct_6epochs_scale01_crack_focused"
TARGET = PROJECT / RUN
DATASET = ROOT / "data/datasets/yolo"
DATA = REPORT / "data_crack_focused.yaml"
MANIFEST = REPORT / "train_crack_focused.txt"
RELATIVE = REPORT / "selected_images_relative.txt"
SETTINGS = REPORT / "experiment_settings.json"
DIGEST = "6e76998f55e0b4829dff2e7a78d2181037280d9077da7902a84eff0917efb4c7"
TRAIN_COUNTS = (361, 512, 228, 95, 99, 45)
FEATURE_COUNTS = TRAIN_COUNTS + (70, 30, 3, 125)
require = day25.require


def verify_epoch_log(path):
    require(path.is_file(), f"Missing training log: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        epoch = next((k for k in reader.fieldnames or [] if k.strip() == "epoch"), None)
    require(epoch is not None and
            [int(float(r[epoch])) for r in rows] == list(range(1, 7)),
            f"Expected six completed epochs: {path}")
    return len(rows)


def protected_paths():
    paths = [ROOT / "yolo11n.pt", DATASET / "data.yaml",
             DATA, MANIFEST, RELATIVE, SETTINGS,
             day29.DAY24 / "data_class_aware.yaml",
             day29.DAY24 / "train_class_aware.txt",
             day29.DAY24 / "selected_images_relative.txt",
             day29.DAY24 / "experiment_settings.json",
             AWARE / "day25_experiment_settings.json"]
    for directory in (BASE, AWARE):
        paths.extend(directory / n for n in
                     ("args.yaml", "results.csv", "weights/best.pt", "weights/last.pt"))
    return paths


def fingerprint_protected_files():
    result = {}
    for path in protected_paths():
        require(path.is_file() and path.stat().st_size > 0,
                f"Missing or empty protected source: {path}")
        result[str(path.relative_to(ROOT).as_posix())] = day25.sha_file(path)
    return result


def verify_labels(full, train, val, old_report):
    train_root = (DATASET / "images/train").resolve()
    train_labels = (DATASET / "labels/train").resolve()
    val_root = (DATASET / "images/val").resolve()
    val_labels = (DATASET / "labels/val").resolve()

    full_counts, full_hash = day25.label_summary(full, train_root, train_labels)
    selected_counts, selected_hash = day25.label_summary(train, train_root, train_labels)
    val_counts, val_hash = day25.label_summary(val, val_root, val_labels)
    require(full_counts == tuple(day29.FULL[:6]) and full_hash == day29.LABEL_DIGEST,
            "Original full training labels changed")
    require(selected_counts == TRAIN_COUNTS, "Day 29 selected raw class counts changed")
    require(val_counts == day25.VAL_COUNTS and val_hash == old_report["validation_label_sha256"],
            "Original validation labels differ from Day 25")
    require(day25.digest_paths(val, val_root) == old_report["validation_manifest_sha256"],
            "Validation manifest differs from Day 25")
    expected_labels = {(train_labels / p.relative_to(train_root).with_suffix(".txt")).resolve()
                       for p in full}
    require({p.resolve() for p in train_labels.rglob("*.txt")} == expected_labels,
            "Unexpected original training label files")
    return {"original_training_label_sha256": full_hash,
            "selected_label_sha256": selected_hash,
            "validation_label_sha256": val_hash}


def verify_source_yaml(expected):
    new = day25.mapping(DATA)
    day25.validate_names(new)
    # The selector constructs this exact YAML from the original data YAML.
    # Equality also rejects unexpected extra settings in the training YAML.
    require(new == expected, "Day 29 dataset YAML differs from the verified source configuration")
    root = DATASET.resolve()
    require(day25.resolve(new.get("path"), DATA.parent) == root, "Dataset root differs")
    require(day25.resolve(new.get("train"), root) == MANIFEST.resolve(),
            "Day 29 YAML must point to the explicit verified manifest")
    require(day25.resolve(new.get("val"), root) == (root / "images/val").resolve(),
            "Original validation path differs")
    require(day25.resolve(new.get("test"), root) == (root / "images/test").resolve(),
            "Reserved test path differs")


def preflight():
    import numpy as np
    import torch
    import ultralytics
    from ultralytics.cfg import get_cfg

    require(not TARGET.exists(),
            f"Output already exists: {TARGET}. Preserve it; do not overwrite.")
    # The Day 25 comparison preflight is read-only; it verifies past weights,
    # settings, six epochs, historical metrics and original validation identity.
    _, old_report, val, _, _ = comparison.verify_inputs()
    baseline = day25.mapping(BASE / "args.yaml")
    aware_args = day25.mapping(AWARE / "args.yaml")
    initial = day25.resolve(aware_args.get("model"), ROOT)
    require(initial == (ROOT / "yolo11n.pt").resolve() and initial.is_file(),
            "Expected original fresh local pretrained weights")

    # Re-read original TRAIN data with the Day 29 selector's real audit
    # (does not rerun the optimizer, write manifests or scan reserved test).
    full, names, aware_indices, matrix, _, expected_yaml, version = day29.verify_inputs()
    require(version == ultralytics.__version__, "Day 29 loader version differs")
    verify_source_yaml(expected_yaml)

    meta = json.loads(SETTINGS.read_text(encoding="utf-8-sig"))
    for key, value in {
        "day": 29, "split": "train", "full_images": 2816, "selected_images": 563,
        "full_annotations": 6211, "selected_annotations": 1340,
        "selected_manifest_sha256": DIGEST,
        "source_training_label_digest_sha256": day29.LABEL_DIGEST,
        "day20_manifest_sha256": day29.DAY20_DIGEST,
        "day24_manifest_sha256": day29.DAY24_DIGEST,
        "day24_loader_file_sha256": day29.DAY24_LOADER_DIGEST,
        "loader_manifest_verified": True,
        "ultralytics_version": ultralytics.__version__,
        "achieved_counts": list(FEATURE_COUNTS),
        "feature_order": list(day29.FEATURES),
        "crack_target": 228, "crack_target_met": True, "seed": 29,
        "recommended_training_fraction": 1.0,
        "training_labels_modified": False,
    }.items():
        require(meta.get(key) == value, f"Day 29 setting differs: {key}")

    rel = day25.read_lines(RELATIVE)
    require(len(rel) == len(set(rel)) == 563 and day25.sha_names(rel) == DIGEST,
            "Day 29 selected relative manifest identity changed")
    require(day25.sha_file(MANIFEST) == meta["selected_loader_file_sha256"],
            "Day 29 explicit loader manifest hash changed")
    by_name = {name: i for i, name in enumerate(names)}
    require(set(rel) <= by_name.keys(), "Selected images are not in original TRAIN")
    indices = np.array([by_name[n] for n in rel], dtype=int)
    require(tuple(matrix[indices].sum(axis=0)) == FEATURE_COUNTS,
            "Actual Day 29 class/geometry totals differ")
    require(int(np.count_nonzero(matrix[indices, 2])) == 114,
            "Day 29 crack-containing image count differs")
    require(len(set(indices) & set(aware_indices)) == 527,
            "Day 24/29 shared image count differs")
    expected_paths = [full[i] for i in indices]
    lines = day25.read_lines(MANIFEST)
    require(all(Path(line).is_absolute() for line in lines),
            "Explicit manifest must use absolute image paths")
    require([Path(line).resolve() for line in lines] == expected_paths,
            "Absolute and relative Day 29 manifests disagree")
    train = day25.get_paths(MANIFEST, 1.0)
    require(len(train) == 563 and set(train) == set(expected_paths)
            and not set(train) & set(val),
            "Installed loader selection differs or overlaps validation")

    hashes = verify_labels(full, train, val, old_report)
    # Also compare both old subsets' current label bytes with Day 25 records.
    train_root = (DATASET / "images/train").resolve()
    labels = (DATASET / "labels/train").resolve()
    for paths, count, field in (
        (full[:563], day25.BASE_COUNTS, "baseline_reconstructed_label_sha256"),
        ([full[i] for i in aware_indices], day25.TRAIN_COUNTS, "selected_label_sha256"),
    ):
        actual, digest = day25.label_summary(paths, train_root, labels)
        require(actual == count and digest == old_report[field],
                f"Historical subset label bytes differ: {field}")

    overrides = {k: v for k, v in aware_args.items() if k not in ("model", "save_dir")}
    overrides.update(data=str(DATA.resolve()), name=RUN)
    require(overrides["fraction"] == 1.0, "Explicit 563-image list must use fraction 1.0")
    get_cfg(overrides={**overrides, "model": str(initial)})
    planned_args = dict(overrides, model=str(initial), save_dir=str(TARGET.resolve()))
    diffs25 = day25.saved_argument_changes(aware_args, planned_args, AWARE)
    diffs20 = day25.saved_argument_changes(baseline, planned_args, BASE)
    require(set(diffs25) == {"data", "name", "save_dir"},
            f"Unexpected Day 25 -> Day 30 config changes: {diffs25}")
    require(set(diffs20) == {"data", "fraction", "name", "save_dir"},
            f"Unexpected Day 20 -> Day 30 config changes: {diffs20}")
    protected = fingerprint_protected_files()
    info = {
        "day": 30, "baseline_run": str(BASE), "day25_run": str(AWARE),
        "output_run": str(TARGET), "ultralytics_version": ultralytics.__version__,
        "torch_version": str(torch.__version__),
        "initial_weights_sha256": old_report["initial_weights_sha256"],
        "day20_best_sha256": old_report["baseline_best_sha256"],
        "day25_best_sha256": old_report["new_best_sha256"],
        "selected_manifest_sha256": DIGEST,
        "loader_file_sha256": meta["selected_loader_file_sha256"],
        "validation_manifest_sha256": old_report["validation_manifest_sha256"],
        **hashes,
        "training_images": len(train), "training_class_counts": list(TRAIN_COUNTS),
        "training_crack_geometry_counts": list(FEATURE_COUNTS[6:]),
        "training_crack_images": 114,
        "validation_images": len(val), "validation_class_counts": list(day25.VAL_COUNTS),
        "day20_to_day30_argument_differences": diffs20,
        "day25_to_day30_argument_differences": diffs25,
        "protected_input_sha256": protected,
        "limitation": ("Image paths and labels verified, not historical image-byte identity. "
                       "Single training seed; different images and annotation density. "
                       "No reserved test evaluation."),
    }
    print("Day 29 manifest, source labels and all four crack geometry strata: verified.")
    print("Fresh pretrained weight identity matches Day 25.")
    print("Original validation identity and historical checkpoint identities: verified.")
    print(f"Verified training: {len(train)} images / {sum(TRAIN_COUNTS)} raw annotations")
    print(f"Verified validation: {len(val)} images / {sum(day25.VAL_COUNTS)} raw annotations")
    print("Class counts (Day 20 -> Day 25 -> Day 30):")
    for name, a, b, c in zip(day25.NAMES, day25.BASE_COUNTS, day25.TRAIN_COUNTS, TRAIN_COUNTS):
        print(f"  {name:<14} {a:>4} -> {b:>4} -> {c:>4}")
    print("Only data, name and save_dir differ from Day 25.")
    print("Epochs: 6 | Image size: 480 | Batch: 2 | CPU | Seed: 42 | Fraction: 1.0")
    print(f"Output directory: {TARGET}")
    print("Installed training configuration check: passed.")
    return initial, overrides, full, train, val, old_report, info


def train_model(initial, overrides, full, train, val, old_report, info):
    from ultralytics import YOLO

    require(not TARGET.exists(), f"Output directory appeared: {TARGET}")
    require(fingerprint_protected_files() == info["protected_input_sha256"],
            "Protected source changed since preflight")
    model = YOLO(str(initial), task="detect")
    checked = {"train_start": False}

    def verify_actual_datasets(trainer):
        for key, loader, paths, counts in (
            ("train", trainer.train_loader, train, TRAIN_COUNTS),
            ("val", trainer.test_loader, val, day25.VAL_COUNTS),
        ):
            ds = loader.dataset
            actual = [Path(p).resolve() for p in ds.im_files]
            require(len(actual) == len(paths) and set(actual) == set(paths),
                    f"Actual {key} loader image set differs")
            require(day25.loaded_counts(ds) == counts,
                    f"Actual {key} loaded annotation counts differ")
        require(Path(trainer.save_dir).resolve() == TARGET.resolve(),
                "Unexpected output directory")
        expected = dict(overrides, model=str(initial))
        diffs = day25.saved_argument_changes(expected, day25.mapping(TARGET / "args.yaml"), TARGET)
        require(not diffs, f"Actual saved training arguments differ before epoch one: {diffs}")
        checked["train_start"] = True
        print("Actual trainer datasets verified: 563 train / 810 val images; class counts match.")

    model.add_callback("on_train_start", verify_actual_datasets)
    print("\nStarting fresh controlled Day 30 training...")
    start = time.perf_counter()
    model.train(**overrides)
    elapsed = time.perf_counter() - start
    require(checked["train_start"], "Training-start verification did not run")
    for name in ("weights/best.pt", "weights/last.pt", "args.yaml", "results.csv"):
        path = TARGET / name
        require(path.is_file() and path.stat().st_size > 0, f"Missing/empty output: {path}")
    completed = verify_epoch_log(TARGET / "results.csv")
    diffs = day25.saved_argument_changes(dict(overrides, model=str(initial)),
                                         day25.mapping(TARGET / "args.yaml"), TARGET)
    unchanged = fingerprint_protected_files() == info["protected_input_sha256"]
    post_labels = verify_labels(full, train, val, old_report)
    labels_unchanged = all(post_labels[k] == info[k] for k in post_labels)
    info.update(actual_trainer_dataset_check=True, completed_epochs=completed,
                training_call_wall_seconds=elapsed,
                unexpected_saved_argument_differences=diffs,
                protected_input_files_unchanged=unchanged,
                original_and_selected_label_hashes_unchanged=labels_unchanged,
                new_best_sha256=day25.sha_file(TARGET / "weights/best.pt"),
                new_last_sha256=day25.sha_file(TARGET / "weights/last.pt"))
    with (TARGET / "day30_experiment_settings.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    require(unchanged and labels_unchanged, "Original sources changed; stop and investigate")
    require(not diffs, f"Unexpected saved training argument differences: {diffs}")
    print("Verified all six epochs, saved arguments and unchanged protected sources.")
    print(f"Training call wall time: {elapsed:.1f} seconds")
    print(f"Best weights: {TARGET / 'weights/best.pt'}")
    print(f"Last weights: {TARGET / 'weights/last.pt'}")
    print("Day 30 controlled crack-focused training completed successfully!")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Verify inputs only; no training or run directory")
    args = parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 30 CRACK-FOCUSED TRAINING =====")
    checked = preflight()
    if args.dry_run:
        print("Dry run completed successfully! No training performed and no run directory created.")
        return
    train_model(*checked)


if __name__ == "__main__":
    main()
