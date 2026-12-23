"""Day 14: fixed-threshold diagnostic error analysis for AutoInspect AI.

Run from the repository root, or invoke this script from another directory.
This is an independent diagnostic matcher, not the official YOLO mAP metric.
Only the original validation split is analyzed; no weights are updated.
"""

import argparse
import csv
import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "data/processed/training/cpu_pilot/weights/best.pt"
IMAGES = ROOT / "data/datasets/yolo/images/val"
LABELS = ROOT / "data/datasets/yolo/labels/val"
OUTPUT = ROOT / "data/processed/evaluation/day14_errors"
NAMES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ERROR_TYPES = (
    "classification_error",
    "localization_error",
    "classification_and_localization_error",
    "extra_overlapping_prediction",
    "unmatched_prediction",
    "missed_ground_truth",
)
MAX_SAMPLES_PER_ERROR = 3


@dataclass(frozen=True)
class Box:
    class_id: int
    xyxy: tuple
    confidence: float = 1.0


@dataclass(frozen=True)
class Event:
    error_type: str
    gt_index: int | None
    pred_index: int | None
    iou: float | None


def box_iou(box_a, box_b):
    """Intersection over Union for two pixel-coordinate xyxy boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def clipped_box(coords, width, height):
    x1, y1, x2, y2 = coords
    return (
        max(0.0, min(float(width), x1)),
        max(0.0, min(float(height), y1)),
        max(0.0, min(float(width), x2)),
        max(0.0, min(float(height), y2)),
    )


def read_ground_truth(label_file, width, height):
    """Read YOLO normalized class/center/width/height labels."""
    labels = []
    for line_number, line in enumerate(
        label_file.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            fields = line.split()
            if len(fields) != 5:
                raise ValueError("expected 5 YOLO detection fields")
            class_id = int(fields[0])
            cx, cy, bw, bh = map(float, fields[1:])
            if not 0 <= class_id < len(NAMES):
                raise ValueError("invalid class ID")
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (cx, cy, bw, bh)):
                raise ValueError("invalid normalized coordinates")
            if bw <= 0 or bh <= 0:
                raise ValueError("nonpositive bounding box dimensions")
            coords = clipped_box(
                ((cx - bw / 2) * width, (cy - bh / 2) * height,
                 (cx + bw / 2) * width, (cy + bh / 2) * height),
                width, height,
            )
            if coords[2] <= coords[0] or coords[3] <= coords[1]:
                raise ValueError("empty clipped box")
        except ValueError as exc:
            raise ValueError(f"{label_file}, line {line_number}: {exc}") from exc
        labels.append(Box(class_id, coords))
    return labels


def read_predictions(result):
    """Read original-image pixel coordinates from Ultralytics Results."""
    if result.boxes is None or len(result.boxes) == 0:
        return []
    boxes = result.boxes
    coordinates = boxes.xyxy.cpu().tolist()
    classes = boxes.cls.cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    predictions = []
    for coords, cls, confidence in zip(coordinates, classes, confidences):
        class_id = int(cls)
        if not 0 <= class_id < len(NAMES):
            raise ValueError(f"Unexpected predicted class ID: {class_id}")
        predictions.append(Box(class_id, tuple(coords), float(confidence)))
    return predictions


def match_events(gt, predictions, match_iou=0.50, lower_iou=0.10):
    """Assign each prediction and GT to at most one diagnostic event.

    In descending confidence order, match each prediction to the highest
    IoU available GT. Do correct class + high overlap first, followed by
    class errors, localization errors, and combined errors. Leftover
    predictions and GTs become separate error events.
    """
    overlaps = [[box_iou(p.xyxy, g.xyxy) for g in gt] for p in predictions]
    used_gt, used_pred, events = set(), set(), []
    order = sorted(range(len(predictions)), key=lambda i: (-predictions[i].confidence, i))
    stages = (
        ("true_positive", True, match_iou, None),
        ("classification_error", False, match_iou, None),
        ("localization_error", True, lower_iou, match_iou),
        ("classification_and_localization_error", False, lower_iou, match_iou),
    )
    for kind, same_class, minimum, maximum in stages:
        for pi in order:
            if pi in used_pred:
                continue
            candidates = [
                gi for gi in range(len(gt))
                if gi not in used_gt
                and (predictions[pi].class_id == gt[gi].class_id) == same_class
                and overlaps[pi][gi] >= minimum
                and (maximum is None or overlaps[pi][gi] < maximum)
            ]
            if not candidates:
                continue
            gi = max(candidates, key=lambda i: (overlaps[pi][i], -i))
            events.append(Event(kind, gi, pi, overlaps[pi][gi]))
            used_gt.add(gi)
            used_pred.add(pi)
    for pi in order:
        if pi not in used_pred:
            best = max(overlaps[pi], default=0.0)
            kind = "extra_overlapping_prediction" if best >= match_iou else "unmatched_prediction"
            events.append(Event(kind, None, pi, best))
    for gi in range(len(gt)):
        if gi not in used_gt:
            best = max((row[gi] for row in overlaps), default=0.0)
            events.append(Event("missed_ground_truth", gi, None, best))
    assert sum(e.gt_index is not None for e in events) == len(gt)
    assert sum(e.pred_index is not None for e in events) == len(predictions)
    return events


def metrics(tp, fp, fn):
    return {
        "precision_percent": round(100 * tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall_percent": round(100 * tp / (tp + fn), 4) if tp + fn else 0.0,
    }


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_example(cv2, result, event, gt, predictions, path, image_name):
    """Draw only the relevant error event, with GT green and predicted red."""
    image = result.orig_img.copy()
    height, width = image.shape[:2]
    scale = min(1.0, 1200 / max(width, height))
    if scale < 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
    canvas = cv2.copyMakeBorder(image, 80, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))

    def draw(box, color, label):
        x1, y1, x2, y2 = (round(v * scale) for v in box.xyxy)
        x1, x2 = min(image.shape[1] - 1, x1), min(image.shape[1] - 1, x2)
        y1, y2 = min(image.shape[0] - 1, y1), min(image.shape[0] - 1, y2)
        cv2.rectangle(canvas, (x1, y1 + 80), (x2, y2 + 80), color, 2)
        cv2.putText(canvas, label, (x1, max(92, y1 + 76)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)

    if event.gt_index is not None:
        g = gt[event.gt_index]
        draw(g, (0, 220, 0), f"GT: {NAMES[g.class_id]}")
    if event.pred_index is not None:
        p = predictions[event.pred_index]
        draw(p, (0, 0, 255), f"P: {NAMES[p.class_id]} {p.confidence:.2f}")
    cv2.putText(canvas, event.error_type.replace("_", " ").upper(),
                (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{image_name} | Green: GT | Red: prediction",
                (8, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not save {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conf", type=float, default=0.25, help="Minimum detection confidence")
    parser.add_argument("--match-iou", type=float, default=0.50, help="IoU needed for a correct match")
    parser.add_argument("--lower-iou", type=float, default=0.10, help="Minimum overlap for localization diagnostics")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test image count")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or not 0 < args.lower_iou < args.match_iou <= 1:
        parser.error("Require 0 <= conf <= 1 and 0 < lower-iou < match-iou <= 1.")
    if args.imgsz <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("Image size and limit must be positive.")
    for path, expected in ((CHECKPOINT, "file"), (IMAGES, "dir"), (LABELS, "dir")):
        if not (path.is_file() if expected == "file" else path.is_dir()):
            raise FileNotFoundError(path)

    image_files = sorted(p for p in IMAGES.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_files:
        raise ValueError("No validation images found.")
    if len({p.stem for p in image_files}) != len(image_files):
        raise ValueError("Duplicate image stems would make label matching ambiguous.")
    if args.limit is not None:
        image_files = image_files[:args.limit]
    missing = [p.name for p in image_files if not (LABELS / f"{p.stem}.txt").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing validation labels (first 5): {missing[:5]}")

    # Keep imports here so the matching logic can be tested independently.
    import cv2
    import ultralytics
    from ultralytics import YOLO

    model = YOLO(str(CHECKPOINT))
    names = model.names
    if len(names) != len(NAMES) or tuple(
        str(names[i]).lower().replace("_", " ").strip() for i in range(len(NAMES))
    ) != NAMES:
        raise ValueError(f"Unexpected checkpoint classes: {names}")

    run_dir = OUTPUT if args.limit is None else OUTPUT.with_name(f"{OUTPUT.name}_smoke")
    if run_dir.exists():
        run_dir = run_dir.with_name(f"{run_dir.name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    sample_dir = run_dir / "error_examples"
    sample_dir.mkdir(parents=True, exist_ok=False)
    settings = {
        "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
        "split": "validation", "images_requested": len(image_files), "device": "cpu",
        "image_size": args.imgsz, "confidence_threshold": args.conf,
        "match_iou": args.match_iou, "lower_iou": args.lower_iou,
        "nms_iou": 0.70, "max_det": 300, "ultralytics_version": ultralytics.__version__,
        "matching": "class-aware greedy confidence order, then diagnostic error pairing",
        "note": "Fixed-threshold diagnostics; not official YOLO validation/mAP.",
    }
    (run_dir / "diagnostic_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    counts = [Counter() for _ in NAMES]
    event_counts, sample_counts = Counter(), Counter()
    event_rows, image_rows = [], []
    start = time.perf_counter()
    print(f"Analyzing {len(image_files)} validation images on CPU...")
    for index, image_path in enumerate(image_files, start=1):
        result = model.predict(
            source=str(image_path), imgsz=args.imgsz, conf=args.conf,
            iou=0.70, max_det=300, device="cpu", verbose=False, save=False
        )[0]
        height, width = result.orig_shape
        gt = read_ground_truth(LABELS / f"{image_path.stem}.txt", width, height)
        predictions = read_predictions(result)
        events = match_events(gt, predictions, args.match_iou, args.lower_iou)
        image_counts = Counter()
        for event in events:
            g = gt[event.gt_index] if event.gt_index is not None else None
            p = predictions[event.pred_index] if event.pred_index is not None else None
            kind = event.error_type
            event_counts[kind] += 1
            image_counts[kind] += 1
            if g is not None:
                counts[g.class_id]["ground_truth"] += 1
            if p is not None:
                counts[p.class_id]["predictions"] += 1
            if kind == "true_positive":
                counts[g.class_id]["tp"] += 1
            else:
                if g is not None:
                    counts[g.class_id]["fn"] += 1
                if p is not None:
                    counts[p.class_id]["fp"] += 1
                sample_path = ""
                if sample_counts[kind] < MAX_SAMPLES_PER_ERROR:
                    sample_counts[kind] += 1
                    sample = sample_dir / f"{kind}_{sample_counts[kind]:02d}.jpg"
                    save_example(cv2, result, event, gt, predictions, sample, image_path.name)
                    sample_path = sample.relative_to(run_dir).as_posix()
                event_rows.append({
                    "image": image_path.name, "error_type": kind,
                    "ground_truth_class": NAMES[g.class_id] if g is not None else "",
                    "predicted_class": NAMES[p.class_id] if p is not None else "",
                    "confidence": round(p.confidence, 6) if p is not None else "",
                    "iou_or_best_overlap": round(event.iou, 6),
                    "ground_truth_box_xyxy": json.dumps(g.xyxy) if g is not None else "",
                    "prediction_box_xyxy": json.dumps(p.xyxy) if p is not None else "",
                    "example_image": sample_path,
                })
        image_rows.append({
            "image": image_path.name, "ground_truth": len(gt), "predictions": len(predictions),
            "true_positive": image_counts["true_positive"],
            **{kind: image_counts[kind] for kind in ERROR_TYPES},
        })
        if index == 1 or index % 50 == 0 or index == len(image_files):
            print(f"Processed {index}/{len(image_files)} images")

    class_rows = []
    for name, c in zip(NAMES, counts):
        assert c["ground_truth"] == c["tp"] + c["fn"]
        assert c["predictions"] == c["tp"] + c["fp"]
        class_rows.append({
            "class": name, "ground_truth": c["ground_truth"], "predictions": c["predictions"],
            "true_positives": c["tp"], "false_positives": c["fp"], "false_negatives": c["fn"],
            **metrics(c["tp"], c["fp"], c["fn"]),
        })
    gt_total = sum(c["ground_truth"] for c in counts)
    pred_total = sum(c["predictions"] for c in counts)
    tp, fp, fn = (sum(c[key] for c in counts) for key in ("tp", "fp", "fn"))
    summary = {
        "images_analyzed": len(image_rows), "ground_truth": gt_total,
        "predictions": pred_total, "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, **metrics(tp, fp, fn),
        **{kind: event_counts[kind] for kind in ERROR_TYPES},
        "elapsed_seconds": round(time.perf_counter() - start, 2),
    }
    assert gt_total == tp + fn and pred_total == tp + fp
    write_csv(run_dir / "per_class_error_summary.csv", class_rows, list(class_rows[0]))
    write_csv(run_dir / "overall_error_summary.csv", [summary], list(summary))
    write_csv(run_dir / "image_error_summary.csv", image_rows, list(image_rows[0]))
    write_csv(run_dir / "detection_errors.csv", event_rows, [
        "image", "error_type", "ground_truth_class", "predicted_class", "confidence",
        "iou_or_best_overlap", "ground_truth_box_xyxy", "prediction_box_xyxy", "example_image",
    ])

    print("\n=== DAY 14 DETECTION ERROR ANALYSIS ===")
    for key, value in summary.items():
        print(f"{key.replace('_', ' ').title()}: {value}")
    if args.limit is None and (len(image_rows) != 810 or gt_total != 1744):
        print("WARNING: expected 810 validation images and 1744 ground-truth annotations. Check dataset.")
    print(f"\nReports and examples saved to: {run_dir}")
    print("Detection error analysis completed successfully.")


if __name__ == "__main__":
    main()
