"""AutoInspect AI - Day 23: audit the historical training subset.

Read only original training images and labels. Reproduce the current
Ultralytics loader's fraction selection using the installed implementation.
No training, inference, validation/test scanning, or dataset changes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/datasets/yolo/data.yaml"
ARGS = ROOT / "data/processed/training/cpu_pilot_480_20pct_6epochs_scale01/args.yaml"
OUTPUT = ROOT / "data/processed/evaluation/day23_training_dataset_audit"
NAMES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
EXPECTED_IMAGES, EXPECTED_ANNOTATIONS = 2816, 6211
FRACTION, SIZE, SEED, EPOCHS, SCALE = 0.20, 480, 42, 6, 0.1
GROUPS = ("full_train", "pilot_subset", "not_selected")
SMALL_AREA, THIN_SIDE = 1024, 16


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_yaml(path):
    require(path.is_file(), f"Missing file: {path}")
    with path.open(encoding="utf-8-sig") as f:
        data = yaml.safe_load(f)
    require(isinstance(data, dict), f"Invalid YAML mapping: {path}")
    return data


def verify_config():
    cfg, args = read_yaml(DATA), read_yaml(ARGS)
    names = cfg.get("names")
    if isinstance(names, dict):
        require(set(names) == set(range(6)), "Invalid class ID mapping")
        names = [names[i] for i in range(6)]
    require(cfg.get("nc") == 6 and tuple(names or ()) == NAMES, "Class mapping changed")
    require(cfg.get("train") == "images/train" and cfg.get("val") == "images/val",
            "Unexpected dataset paths; stop rather than audit wrong split")
    dataset_root = Path(cfg["path"]).resolve()
    require(dataset_root == DATA.parent.resolve(), "Dataset path differs from expected project path")
    require(Path(args["data"]).resolve() == DATA.resolve(), "Historical run used another dataset")
    expected = {"fraction": FRACTION, "seed": SEED, "imgsz": SIZE,
                "epochs": EPOCHS, "scale": SCALE}
    require(all(args.get(k) == v for k, v in expected.items()),
            "Day 20 training settings differ")
    images, labels = dataset_root / "images/train", dataset_root / "labels/train"
    require(images.is_dir() and labels.is_dir(), "Missing train image or label folder")
    return images, labels


def select_images(images):
    # Use the user's installed loader itself (no dataset initialization or
    # cache construction). Independent assertions verify the observed algorithm.
    import ultralytics
    from ultralytics.data.base import BaseDataset

    def get(fraction):
        stub = SimpleNamespace(fraction=fraction, prefix="Day 23: ")
        return BaseDataset.get_img_files(stub, str(images))

    full = get(1.0)
    selected = get(FRACTION)
    require(full == sorted(full), "Installed loader does not return sorted paths")
    expected_count = max(1, round(len(full) * FRACTION))
    require(selected == full[:expected_count],
            "Installed loader's fraction selection differs from observed first-N behavior")
    paths = [Path(x).resolve() for x in full]
    require(len(paths) == len(set(paths)), "Duplicate image paths")
    for path in paths:
        require(path.is_file() and path.is_relative_to(images.resolve()),
                f"Image outside original train folder or missing: {path}")
    require(len(paths) == EXPECTED_IMAGES, f"Expected {EXPECTED_IMAGES} train images; found {len(paths)}")
    return paths, expected_count, ultralytics.__version__


def pct(a, b):
    return round(100.0 * a / b, 6) if b else None


def read_labels(path):
    require(path.is_file(), f"Missing label: {path}")
    records = []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        require(len(parts) == 5, f"{path}:{n}: expected 5 YOLO detection fields")
        try:
            c, x, y, w, h = map(float, parts)
        except ValueError as e:
            raise ValueError(f"{path}:{n}: invalid numeric value") from e
        require(all(math.isfinite(v) for v in (c, x, y, w, h))
                and c.is_integer() and 0 <= c < len(NAMES)
                and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1,
                f"{path}:{n}: invalid class or normalized box")
        # Allow minor serialization rounding at image edges, but flag clipping
        # separately instead of silently modifying original coordinates.
        clipped = x - w / 2 < -1e-5 or y - h / 2 < -1e-5 or x + w / 2 > 1 + 1e-5 or y + h / 2 > 1 + 1e-5
        records.append((int(c), x, y, w, h, int(clipped)))
    return records


def image_geometry(path):
    with Image.open(path) as im:
        width, height = im.size
        orientation = im.getexif().get(274, 1)
    # Orient dimensions for a nominal upright image. No augmentation applied.
    if orientation in (5, 6, 7, 8):
        width, height = height, width
    require(min(width, height) > 9, f"Image is too small for training: {path}")
    return width, height, orientation


def audit(images, labels, paths, n_selected):
    manifest, geometry = [], []
    label_paths = set()
    for index, path in enumerate(paths):
        rel = path.relative_to(images.resolve())
        label = (labels / rel.with_suffix(".txt")).resolve()
        require(label not in label_paths, f"Multiple images map to the same label: {label}")
        label_paths.add(label)
        records = read_labels(label)
        width, height, orientation = image_geometry(path)
        group = "pilot_subset" if index < n_selected else "not_selected"
        counts = Counter(r[0] for r in records)
        seen = set()
        duplicates = 0
        for n, (c, x, y, w, h, clipped) in enumerate(records, 1):
            key = (c, x, y, w, h)
            duplicate = int(key in seen)
            seen.add(key)
            duplicates += duplicate
            gain = min(SIZE / width, SIZE / height)
            bw, bh = w * width * gain, h * height * gain
            area, short = bw * bh, min(bw, bh)
            geometry.append({
                "image": rel.as_posix(), "group": group, "annotation_index": n,
                "class_id": c, "class": NAMES[c],
                "projected_width_px": round(bw, 6),
                "projected_height_px": round(bh, 6),
                "projected_area_px2": round(area, 6),
                "projected_short_side_px": round(short, 6),
                "small": int(area < SMALL_AREA), "thin": int(short < THIN_SIDE),
                "duplicate_label_row": duplicate, "out_of_bounds_box": clipped,
            })
        manifest.append({
            "order": index + 1, "image": rel.as_posix(),
            "label": label.relative_to(labels.resolve()).as_posix(), "group": group,
            "width": width, "height": height, "exif_orientation": orientation,
            "annotations": len(records), "duplicate_label_rows": duplicates,
            **{name: counts[c] for c, name in enumerate(NAMES)},
        })
        if (index + 1) % 500 == 0:
            print(f"Audited {index + 1}/{len(paths)} images")
    orphan_labels = sorted(p.relative_to(labels.resolve()).as_posix()
                           for p in labels.rglob("*.txt") if p.resolve() not in label_paths)
    return manifest, geometry, orphan_labels


def summarize(manifest, geometry):
    images = defaultdict(list)
    annotations = defaultdict(list)
    for row in manifest:
        images["full_train"].append(row)
        images[row["group"]].append(row)
    for row in geometry:
        annotations["full_train"].append(row)
        annotations[row["group"]].append(row)

    groups, coverage, sizes = [], [], []
    for group in GROUPS:
        ims, ann = images[group], annotations[group]
        groups.append({
            "group": group, "images": len(ims), "annotations": len(ann),
            "image_coverage_pct": pct(len(ims), len(manifest)),
            "annotation_coverage_pct": pct(len(ann), len(geometry)),
            "empty_label_images": sum(r["annotations"] == 0 for r in ims),
            "duplicate_label_rows": sum(r["duplicate_label_row"] for r in ann),
            "out_of_bounds_boxes": sum(r["out_of_bounds_box"] for r in ann),
            "weak_annotations": sum(r["class_id"] in (0, 1, 2) for r in ann),
        })
        for c, name in enumerate(NAMES):
            rows = [r for r in ann if r["class_id"] == c]
            whole = [r for r in geometry if r["class_id"] == c]
            count, full_count = len(rows), len(whole)
            image_count = sum(r[name] > 0 for r in ims)
            full_image_count = sum(r[name] > 0 for r in manifest)
            expected_count = full_count * len(ims) / len(manifest)
            coverage.append({
                "group": group, "class_id": c, "class": name, "images": len(ims),
                "images_with_class": image_count,
                "image_prevalence_pct": pct(image_count, len(ims)),
                "class_image_coverage_pct": pct(image_count, full_image_count),
                "annotations": count, "annotation_share_pct": pct(count, len(ann)),
                "class_annotation_coverage_pct": pct(count, full_count),
                "expected_annotations_at_proportional_coverage": round(expected_count, 6),
                "observed_minus_expected": round(count - expected_count, 6),
            })
            for kind, key in (("area", "small"), ("short_side", "thin")):
                for flag in (1, 0):
                    bin_count = sum(r[key] == flag for r in rows)
                    full_bin_count = sum(r[key] == flag for r in whole)
                    sizes.append({
                        "group": group, "class_id": c, "class": name,
                        "geometry": kind,
                        "bin": ("area < 1024" if flag else "area >= 1024")
                            if kind == "area" else ("short side < 16" if flag else "short side >= 16"),
                        "annotations": bin_count, "class_annotations": count,
                        "within_class_pct": pct(bin_count, count),
                        "full_train_bin_annotations": full_bin_count,
                        "bin_coverage_pct": pct(bin_count, full_bin_count),
                    })
    # Check independently that all counts reconcile.
    for key in ("images", "annotations", "weak_annotations", "duplicate_label_rows", "out_of_bounds_boxes"):
        require(groups[0][key] == groups[1][key] + groups[2][key], f"Partition mismatch: {key}")
    for c in range(len(NAMES)):
        require(coverage[c]["annotations"] == coverage[c + 6]["annotations"] + coverage[c + 12]["annotations"],
                f"Class count reconciliation failed: {NAMES[c]}")
    require(len(coverage) == 18 and len(sizes) == 72, "Unexpected report dimensions")
    return groups, coverage, sizes


def write_csv(path, rows):
    require(bool(rows), f"No rows to write: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Verify settings and selected paths only; no reports")
    options = parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 23 TRAINING DATASET AUDIT =====")
    images, labels = verify_config()
    paths, n_selected, version = select_images(images)
    print(f"Ultralytics: {version}")
    print(f"Training images: {len(paths)}")
    print(f"Day 20 fraction: {FRACTION} | Selected: {n_selected} | Not selected: {len(paths) - n_selected}")
    print("Selection rule: first N lexicographically sorted image paths (verified against installed loader)")
    print(f"First selected: {paths[0].relative_to(images.resolve())}")
    print(f"Last selected: {paths[n_selected-1].relative_to(images.resolve())}")
    print("Only original TRAIN images and labels are audited.")
    if options.dry_run:
        print("Dry run completed successfully! No training or audit reports produced.")
        return
    manifest, geometry, orphan_labels = audit(images, labels, paths, n_selected)
    require(len(geometry) == EXPECTED_ANNOTATIONS,
            f"Expected {EXPECTED_ANNOTATIONS} train annotation rows; found {len(geometry)}")
    require(not orphan_labels, f"Orphan labels: {orphan_labels[:5]}")
    groups, coverage, sizes = summarize(manifest, geometry)
    duplicate = groups[0]["duplicate_label_rows"]
    outside = groups[0]["out_of_bounds_boxes"]
    if duplicate or outside:
        print(f"WARNING: {duplicate} duplicate label rows; {outside} out-of-bounds boxes.")
        print("Counts are raw annotation rows; Ultralytics may filter labels during training.")
    print("\n===== TRAINING SUBSET COVERAGE =====")
    print(f"{'Class':<15}{'Full labels':>12}{'Pilot labels':>13}{'Coverage %':>13}{'Full images*':>14}{'Pilot images*':>15}")
    for full, pilot in zip(coverage[:6], coverage[6:12]):
        print(f"{full['class']:<15}{full['annotations']:>12}{pilot['annotations']:>13}"
              f"{pilot['class_annotation_coverage_pct']:>13.2f}{full['images_with_class']:>14}{pilot['images_with_class']:>15}")
    print("*Images containing the class; an image may contain more than one class.")
    print("\n===== WEAK-CLASS GEOMETRY =====")
    for row in sizes:
        if row["group"] == "pilot_subset" and row["class_id"] in (0, 1, 2) and ("<" in row["bin"]):
            val = row["bin_coverage_pct"]
            display = f"{val:.2f}%" if val is not None else "N/A"
            print(f"{row['class']:<8} | {row['bin']:<16} | {row['annotations']}/{row['full_train_bin_annotations']} | coverage {display}")
    print(f"Selected annotation rows: {groups[1]['annotations']}/{len(geometry)} ({groups[1]['annotation_coverage_pct']:.2f}%)")
    print(f"Selected weak-class rows: {groups[1]['weak_annotations']}/{groups[0]['weak_annotations']}")
    print(f"Quality indicators: duplicate rows={duplicate}, out-of-bounds boxes={outside}, orphan labels={len(orphan_labels)}")
    metadata = {
        "project": "AutoInspect AI", "day": 23, "dataset_split": "train",
        "dataset_yaml": DATA.relative_to(ROOT).as_posix(),
        "historical_args": ARGS.relative_to(ROOT).as_posix(),
        "ultralytics_version": version, "fraction": FRACTION, "imgsz": SIZE,
        "seed": SEED, "epochs": EPOCHS, "scale": SCALE,
        "selection_rule": "current installed BaseDataset.get_img_files verified against first N sorted paths",
        "selected_manifest_sha256": hashlib.sha256(
            "\n".join(r["image"] for r in manifest[:n_selected]).encode("utf-8")).hexdigest(),
        "full_images": len(manifest), "selected_images": n_selected,
        "full_annotation_rows": len(geometry),
        "class_names": NAMES, "small_area_boundary_px2": SMALL_AREA,
        "thin_short_side_boundary_px": THIN_SIDE,
        "limitations": [
            "Reconstructs current on-disk candidate subset from the historical args, not a saved historic manifest.",
            "The installed loader selects the same candidate paths; subsequent loader validation may reject files or labels.",
            "Raw YOLO annotation rows, not necessarily effective training targets after loader filtering or augmentation.",
            "Projected box geometry uses nominal isotropic resize to 480 pixels, not augmented training boxes or physical damage size.",
            "Area and shorter-side bins are separate overlapping stratifications.",
            "Image prevalence counts multi-label images in every applicable class; percentages need not sum to 100.",
            "Proportional expected counts are descriptive, not a statistical test or causal explanation.",
            "Image headers and label syntax checked; no full image decode or duplicate-image-content check.",
        ],
        "no_training": True, "no_inference": True, "validation_or_test_scanned": False,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("group_summary.csv", groups), ("class_coverage.csv", coverage),
                           ("size_distribution.csv", sizes), ("image_manifest.csv", manifest),
                           ("annotation_geometry.csv", geometry)):
        write_csv(OUTPUT / filename, rows)
    (OUTPUT / "experiment_settings.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Reports saved to: {OUTPUT}")
    print("Day 23 training dataset audit completed successfully!")


if __name__ == "__main__":
    main()
