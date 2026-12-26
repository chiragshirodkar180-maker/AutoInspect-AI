"""Day 19: controlled diagnostic comparison of Day 11 and Day 18 checkpoints.

Reuse the Day 14 matcher and Day 15 score definitions. Run one CPU inference
pass per image and configuration at confidence 0.01, then filter retained
post-NMS predictions at higher thresholds. This is not official AP/mAP
evaluation. No training, test-split access, or previous-report modification.
"""
import argparse
import csv
import json
import math
import time
from collections import Counter
from datetime import datetime

from analyze_detection_errors import (
    ROOT, IMAGES, LABELS, NAMES, IMAGE_EXTENSIONS, ERROR_TYPES,
    read_ground_truth, read_predictions, match_events, write_csv, save_example,
)
from evaluate_confidence_thresholds import new_counts, summarize

CHECKPOINTS = {
    "Day 11": ROOT / "data/processed/training/cpu_pilot/weights/best.pt",
    "Day 18": ROOT / "data/processed/training/cpu_pilot_480_20pct_6epochs/weights/best.pt",
}
RESOLUTIONS = (320, 480)
THRESHOLDS = (0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50,
              0.65, 0.75, 0.85, 0.90)
FIXED_CONF = 0.25
MATCH_IOU = 0.50
LOWER_IOU = 0.10
NMS_IOU = 0.70
MAX_DET = 300
OUTPUT = ROOT / "data/processed/evaluation/day19_detection_diagnostics"
EXPECTED_COUNTS = (501, 728, 177, 135, 141, 62)
COUNT_KEYS = ("predictions", "true_positives", "false_positives", "false_negatives")


def validate_inputs(limit):
    for path in CHECKPOINTS.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    for directory in (IMAGES, LABELS):
        if not directory.is_dir():
            raise FileNotFoundError(directory)
    files = sorted(p for p in IMAGES.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if len(files) != 810:
        raise ValueError(f"Expected 810 validation images, found {len(files)}.")
    if len({p.stem for p in files}) != len(files):
        raise ValueError("Duplicate validation image stems.")
    # Verify the full validation labels even for a limited smoke run.
    totals = Counter()
    for path in files:
        label = LABELS / f"{path.stem}.txt"
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"Invalid label: {label}")
            cls = int(fields[0])
            coords = tuple(map(float, fields[1:]))
            if not 0 <= cls < len(NAMES) or not all(
                math.isfinite(x) and 0 <= x <= 1 for x in coords
            ) or min(coords[2:]) <= 0:
                raise ValueError(f"Invalid label: {label}")
            totals[cls] += 1
    if tuple(totals[i] for i in range(len(NAMES))) != EXPECTED_COUNTS:
        raise ValueError(f"Validation class counts differ from Day 14: {dict(totals)}")
    if limit is not None and limit >= len(files):
        raise ValueError("Smoke-test limit must be smaller than the full validation split.")
    return files if limit is None else files[:limit]


def record_events(counts, histogram, gt, predictions, events):
    """Aggregate with the same definitions as Day 15, and keep error types."""
    for event in events:
        g = gt[event.gt_index] if event.gt_index is not None else None
        p = predictions[event.pred_index] if event.pred_index is not None else None
        histogram[event.error_type] += 1
        if g is not None:
            counts[g.class_id]["gt"] += 1
        if p is not None:
            counts[p.class_id]["pred"] += 1
        if event.error_type == "true_positive":
            counts[g.class_id]["tp"] += 1
        else:
            if g is not None:
                counts[g.class_id]["fn"] += 1
            if p is not None:
                counts[p.class_id]["fp"] += 1


def rank(row):
    tp, fp, fn = (row[k] for k in COUNT_KEYS[1:])
    den = 2 * tp + fp + fn
    return (2 * tp / den if den else 0.0, row["threshold"])


def evaluate_case(day, size, files, run_dir, YOLO, cv2):
    checkpoint = CHECKPOINTS[day]
    model = YOLO(str(checkpoint))
    names = model.names
    if len(names) != len(NAMES) or tuple(
        str(names[i]).lower().replace("_", " ").strip() for i in range(len(NAMES))
    ) != NAMES:
        raise ValueError(f"Unexpected checkpoint classes: {names}")

    case = {"model": day, "evaluation_resolution": size}
    counts = {t: new_counts() for t in THRESHOLDS}
    histograms = {t: Counter() for t in THRESHOLDS}
    samples = Counter()
    # Preserve representative fixed-confidence errors, limited to three per type.
    example_dir = run_dir / "error_examples" / f"{day.lower().replace(' ', '_')}_{size}"
    example_dir.mkdir(parents=True)
    fixed_events = []
    capped = 0
    total_gt = 0
    start = time.perf_counter()
    print(f"\nEvaluating {day} at {size}px: {len(files)} validation images...")
    for idx, path in enumerate(files, 1):
        result = model.predict(
            source=str(path), imgsz=size, conf=THRESHOLDS[0], iou=NMS_IOU,
            max_det=MAX_DET, device="cpu", verbose=False, save=False
        )[0]
        height, width = result.orig_shape
        gt = read_ground_truth(LABELS / f"{path.stem}.txt", width, height)
        predictions = read_predictions(result)
        total_gt += len(gt)
        capped += int(len(predictions) >= MAX_DET)
        for t in THRESHOLDS:
            retained = predictions if t == THRESHOLDS[0] else [
                p for p in predictions if p.confidence > t
            ]
            events = match_events(gt, retained, MATCH_IOU, LOWER_IOU)
            record_events(counts[t], histograms[t], gt, retained, events)
            if t == FIXED_CONF:
                for event in events:
                    kind = event.error_type
                    if kind == "true_positive":
                        continue
                    g = gt[event.gt_index] if event.gt_index is not None else None
                    p = retained[event.pred_index] if event.pred_index is not None else None
                    example = ""
                    if samples[kind] < 3:
                        samples[kind] += 1
                        sample = example_dir / f"{kind}_{samples[kind]:02d}.jpg"
                        save_example(cv2, result, event, gt, retained, sample, path.name)
                        example = sample.relative_to(run_dir).as_posix()
                    fixed_events.append({
                        **case, "image": path.name, "threshold": t,
                        "error_type": kind,
                        "ground_truth_class": NAMES[g.class_id] if g is not None else "",
                        "predicted_class": NAMES[p.class_id] if p is not None else "",
                        "confidence": round(p.confidence, 6) if p is not None else "",
                        "iou_or_best_overlap": round(event.iou, 6),
                        "ground_truth_box_xyxy": json.dumps(g.xyxy) if g is not None else "",
                        "prediction_box_xyxy": json.dumps(p.xyxy) if p is not None else "",
                        "example_image": example,
                    })
        if idx == 1 or idx % 50 == 0 or idx == len(files):
            print(f"Processed {idx}/{len(files)}")

    elapsed = round(time.perf_counter() - start, 2)
    overall_rows, class_rows, event_rows = [], [], []
    for t in THRESHOLDS:
        overall, per_class = summarize(counts[t], t)
        hist = histograms[t]
        paired = sum(hist[k] for k in ERROR_TYPES[:3])
        assert overall["ground_truth"] == total_gt
        assert overall["true_positives"] == hist["true_positive"]
        assert overall["false_positives"] == paired + hist["extra_overlapping_prediction"] + hist["unmatched_prediction"]
        assert overall["false_negatives"] == paired + hist["missed_ground_truth"]
        overall_rows.append({**case, **overall})
        class_rows.extend({**case, **row} for row in per_class)
        event_rows.extend({**case, "threshold": t, "error_type": kind, "count": hist[kind]}
                          for kind in ("true_positive", *ERROR_TYPES))

    best = max(overall_rows, key=rank)
    result_meta = {**case, "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
                   "images_analyzed": len(files), "ground_truth_annotations": total_gt,
                   "images_reaching_max_det": capped, "elapsed_seconds": elapsed}
    print(f"Best tested pooled F1: {best['f1_percent']:.2f}% at conf={best['threshold']:.2f}")
    if capped:
        print(f"WARNING: {capped} images reached the post-NMS prediction cap.")
    return overall_rows, class_rows, event_rows, fixed_events, result_meta


def baseline_check(rows, full_run):
    """Compare Day 11/320 with the historical Day 15 sweep if available."""
    if not full_run:
        return {"status": "not_checked_smoke"}
    folder = ROOT / "data/processed/evaluation/day15_confidence"
    settings = folder / "confidence_experiment_settings.json"
    report = folder / "confidence_threshold_summary.csv"
    if not settings.is_file() or not report.is_file():
        return {"status": "historical_files_missing"}
    metadata = json.loads(settings.read_text(encoding="utf-8-sig"))
    expected = {
        "checkpoint": CHECKPOINTS["Day 11"].relative_to(ROOT).as_posix(),
        "dataset_split": "validation", "image_size": 320, "images_analyzed": 810,
        "ground_truth_annotations": 1744, "inference_confidence": THRESHOLDS[0],
        "match_iou": MATCH_IOU, "lower_iou": LOWER_IOU, "nms_iou": NMS_IOU,
        "max_det": MAX_DET, "device": "cpu",
    }
    if any(metadata.get(k) != v for k, v in expected.items()):
        return {"status": "historical_settings_differ"}
    with report.open(newline="", encoding="utf-8-sig") as f:
        historic = {float(r["threshold"]): r for r in csv.DictReader(f)}
    expected_thresholds = set(THRESHOLDS[:8])
    if not expected_thresholds.issubset(historic):
        return {"status": "historical_thresholds_missing"}
    current = {r["threshold"]: r for r in rows
               if r["model"] == "Day 11" and r["evaluation_resolution"] == 320}
    differences = []
    for t in sorted(expected_thresholds):
        for k in ("ground_truth", *COUNT_KEYS):
            old, new = int(historic[t][k]), current[t][k]
            if old != new:
                differences.append({"threshold": t, "metric": k, "old": old, "new": new})
    return {"status": "match" if not differences else "different",
            "thresholds_checked": len(expected_thresholds), "differences": differences,
            "day15_day14_baseline_check": metadata.get("day14_baseline_check")}


def build_fixed_comparison(overall_rows):
    rows = [r for r in overall_rows if r["threshold"] == FIXED_CONF]
    index = {(r["model"], r["evaluation_resolution"]): r for r in rows}
    metrics = ("precision_percent", "recall_percent", "f1_percent",
               "weak_class_recall_percent")
    changes = []
    for size in RESOLUTIONS:
        old, new = index["Day 11", size], index["Day 18", size]
        for metric in metrics:
            changes.append({"evaluation_resolution": size, "threshold": FIXED_CONF,
                            "metric": metric, "day11_percent": old[metric],
                            "day18_percent": new[metric],
                            "change_percentage_points": round(new[metric] - old[metric], 4)})
    return rows, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Check input files without inference.")
    parser.add_argument("--limit", type=int, help="Smoke test on first N sorted validation images.")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")
    files = validate_inputs(args.limit)
    print("===== AUTOINSPECT AI - DAY 19 =====")
    for day, path in CHECKPOINTS.items():
        print(f"{day}: {path}")
    print(f"Validation split verified: 810 images, {sum(EXPECTED_COUNTS)} annotations")
    print(f"Images per case: {len(files)} | Resolutions: {RESOLUTIONS}")
    print(f"Thresholds: {THRESHOLDS}")
    print("CPU | Match IoU 0.50 | Lower IoU 0.10 | NMS IoU 0.70 | Max detections 300")
    if args.dry_run:
        print("Dry run completed successfully! No inference or training was performed.")
        return

    import cv2
    import ultralytics
    from ultralytics import YOLO

    run_dir = OUTPUT if args.limit is None else OUTPUT.with_name(OUTPUT.name + "_smoke")
    if run_dir.exists():
        run_dir = run_dir.with_name(f"{run_dir.name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    run_dir.mkdir(parents=True, exist_ok=False)
    overall, classes, errors, fixed_events, cases = [], [], [], [], []
    start = time.perf_counter()
    for day in CHECKPOINTS:
        for size in RESOLUTIONS:
            a, b, c, d, e = evaluate_case(day, size, files, run_dir, YOLO, cv2)
            overall.extend(a); classes.extend(b); errors.extend(c)
            fixed_events.extend(d); cases.append(e)
    if len({x["ground_truth_annotations"] for x in cases}) != 1:
        raise ValueError("Ground-truth totals differ across cases.")
    if args.limit is None and cases[0]["ground_truth_annotations"] != 1744:
        raise ValueError("Unexpected full-run annotation count.")
    fixed, changes = build_fixed_comparison(overall)
    best = [max((r for r in overall if r["model"] == day and
                 r["evaluation_resolution"] == size), key=rank)
            for day in CHECKPOINTS for size in RESOLUTIONS]
    baseline = baseline_check(overall, args.limit is None)

    for filename, rows in (
        ("checkpoint_threshold_comparison.csv", overall),
        ("per_class_threshold_comparison.csv", classes),
        ("error_type_comparison.csv", errors),
        ("fixed_threshold_comparison.csv", fixed),
        ("fixed_threshold_effect.csv", changes),
        ("best_operating_points.csv", best),
    ):
        write_csv(run_dir / filename, rows, list(rows[0]))
    write_csv(run_dir / "fixed_threshold_error_events.csv", fixed_events, [
        "model", "evaluation_resolution", "image", "threshold", "error_type",
        "ground_truth_class", "predicted_class", "confidence", "iou_or_best_overlap",
        "ground_truth_box_xyxy", "prediction_box_xyxy", "example_image",
    ])
    metadata = {
        "dataset_split": "validation", "smoke_test": args.limit is not None,
        "thresholds": THRESHOLDS, "fixed_comparison_threshold": FIXED_CONF,
        "inference_confidence": THRESHOLDS[0], "match_iou": MATCH_IOU,
        "lower_iou": LOWER_IOU, "nms_iou": NMS_IOU, "max_det": MAX_DET,
        "device": "cpu", "ultralytics_version": ultralytics.__version__,
        "cases": cases, "historical_baseline_check": baseline,
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "note": "Retained post-NMS detections filtered at each threshold; not mAP. "
                "Best operating points maximize pooled F1 on validation only. "
                "NMS and max_det can limit available detections. No test evaluation.",
    }
    (run_dir / "experiment_settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n===== FIXED CONFIDENCE COMPARISON (0.25) =====")
    print(f"{'Model':<8} {'Size':>5} {'TP':>6} {'FP':>6} {'FN':>6} {'P %':>8} {'R %':>8} {'F1 %':>8} {'Weak R %':>10}")
    for r in fixed:
        print(f"{r['model']:<8} {r['evaluation_resolution']:>5} "
              f"{r['true_positives']:>6} {r['false_positives']:>6} {r['false_negatives']:>6} "
              f"{r['precision_percent']:>8.2f} {r['recall_percent']:>8.2f} "
              f"{r['f1_percent']:>8.2f} {r['weak_class_recall_percent']:>10.2f}")
    print("\n===== BEST TESTED OPERATING POINTS =====")
    for r in best:
        print(f"{r['model']} / {r['evaluation_resolution']}px | "
              f"Conf {r['threshold']:.2f} | F1 {r['f1_percent']:.2f}% | "
              f"Weak recall {r['weak_class_recall_percent']:.2f}%")
    print(f"Historical Day 15 baseline check: {baseline['status']}")
    if baseline["status"] == "different":
        print("WARNING: Historical counts differ; inspect settings and differences before interpreting.")
    print(f"Reports saved to: {run_dir}")
    print("Controlled detection diagnostics comparison completed successfully!")


if __name__ == "__main__":
    main()
