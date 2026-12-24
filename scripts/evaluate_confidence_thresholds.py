"""Day 15 - Confidence threshold sweep for AutoInspect AI.

Uses the Day 14 diagnostic matcher and the same validation data.
Runs inference once per image at the lowest tested threshold, then filters
the retained detections. It does not train the model or calculate mAP.
"""

import argparse
import csv
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from analyze_detection_errors import (
    ROOT, CHECKPOINT, IMAGES, LABELS, NAMES, IMAGE_EXTENSIONS,
    read_ground_truth, read_predictions, match_events, write_csv,
)

DEFAULT_THRESHOLDS = (0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50)
IMG_SIZE = 320
MATCH_IOU = 0.50
LOWER_IOU = 0.10
NMS_IOU = 0.70
MAX_DET = 300
OUTPUT = ROOT / "data/processed/evaluation/day15_confidence"
WEAK_CLASSES = (0, 1, 2)


def score(tp, fp, fn):
    predicted = tp + fp
    ground_truth = tp + fn
    denominator = 2 * tp + fp + fn
    return {
        "ground_truth": ground_truth,
        "predictions": predicted,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision_percent": round(100 * tp / predicted, 4) if predicted else 0.0,
        "recall_percent": round(100 * tp / ground_truth, 4) if ground_truth else 0.0,
        "f1_percent": round(200 * tp / denominator, 4) if denominator else 0.0,
    }


def new_counts():
    return [Counter() for _ in NAMES]


def update_counts(counts, gt, retained):
    """Reuse the exact Day 14 matching algorithm."""
    events = match_events(gt, retained, MATCH_IOU, LOWER_IOU)
    for event in events:
        g = gt[event.gt_index] if event.gt_index is not None else None
        p = retained[event.pred_index] if event.pred_index is not None else None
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


def summarize(counts, threshold):
    rows = []
    for class_id, (name, c) in enumerate(zip(NAMES, counts)):
        assert c["gt"] == c["tp"] + c["fn"]
        assert c["pred"] == c["tp"] + c["fp"]
        rows.append({
            "threshold": threshold, "class_id": class_id, "class": name,
            **score(c["tp"], c["fp"], c["fn"]),
        })
    combined = score(*(sum(c[k] for c in counts) for k in ("tp", "fp", "fn")))
    weak = score(*(sum(counts[i][k] for i in WEAK_CLASSES) for k in ("tp", "fp", "fn")))
    overall = {
        "threshold": threshold,
        **combined,
        "weak_class_true_positives": weak["true_positives"],
        "weak_class_ground_truth": weak["ground_truth"],
        "weak_class_recall_percent": weak["recall_percent"],
    }
    return overall, rows


def compare_day14(overall, full_run):
    """Optional baseline check; never assume the original CSV is present."""
    baseline_path = ROOT / "data/processed/evaluation/day14_errors/overall_error_summary.csv"
    settings_path = baseline_path.parent / "diagnostic_settings.json"
    candidate = next((row for row in overall if row["threshold"] == 0.25), None)
    if not full_run or candidate is None or not baseline_path.exists() or not settings_path.exists():
        return {"status": "not_checked"}
    with baseline_path.open(newline="", encoding="utf-8-sig") as file:
        baseline = next(csv.DictReader(file))
    metadata = json.loads(settings_path.read_text(encoding="utf-8"))
    expected = {
        "image_size": IMG_SIZE, "confidence_threshold": 0.25,
        "match_iou": MATCH_IOU, "lower_iou": LOWER_IOU,
        "nms_iou": NMS_IOU, "max_det": MAX_DET,
    }
    if any(metadata.get(k) != v for k, v in expected.items()):
        return {"status": "settings_differ"}
    if int(baseline["ground_truth"]) != candidate["ground_truth"]:
        return {"status": "ground_truth_count_differs"}
    keys = ("true_positives", "false_positives", "false_negatives", "predictions")
    previous = {k: int(baseline[k]) for k in keys}
    current = {k: candidate[k] for k in keys}
    return {"status": "match" if previous == current else "different",
            "day14": previous, "day15_threshold_0.25": current}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Optional small verification run")
    parser.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS,
                        help="Confidence thresholds to evaluate")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")
    thresholds = sorted(set(args.thresholds))
    if not thresholds or any(not 0 < t < 1 for t in thresholds):
        parser.error("All confidence thresholds must be between 0 and 1.")
    minimum = thresholds[0]

    for path in (CHECKPOINT, IMAGES, LABELS):
        if not path.exists():
            raise FileNotFoundError(path)
    files = sorted(p for p in IMAGES.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise ValueError("No validation images found.")
    if len({p.stem for p in files}) != len(files):
        raise ValueError("Duplicate image stems would make label matching ambiguous.")
    if args.limit is not None:
        files = files[:args.limit]
    missing = [p.name for p in files if not (LABELS / f"{p.stem}.txt").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing labels: {missing[:5]}")

    import ultralytics
    from ultralytics import YOLO

    model = YOLO(str(CHECKPOINT))
    names = model.names
    if len(names) != len(NAMES) or tuple(
        str(names[i]).lower().replace("_", " ").strip() for i in range(len(NAMES))
    ) != NAMES:
        raise ValueError(f"Unexpected model classes: {names}")

    run_dir = OUTPUT if args.limit is None else OUTPUT.with_name(OUTPUT.name + "_smoke")
    if run_dir.exists():
        run_dir = run_dir.with_name(f"{run_dir.name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    run_dir.mkdir(parents=True, exist_ok=False)

    counts_by_threshold = {t: new_counts() for t in thresholds}
    capped_images = 0
    total_gt = 0
    start = time.perf_counter()
    print(f"Evaluating {len(files)} validation images at {len(thresholds)} confidence thresholds.")
    print(f"One inference pass per image at confidence {minimum:.2f}.")
    for index, path in enumerate(files, start=1):
        result = model.predict(
            source=str(path), imgsz=IMG_SIZE, conf=minimum, iou=NMS_IOU,
            max_det=MAX_DET, device="cpu", verbose=False, save=False
        )[0]
        height, width = result.orig_shape
        gt = read_ground_truth(LABELS / f"{path.stem}.txt", width, height)
        total_gt += len(gt)
        predictions = read_predictions(result)
        if len(predictions) >= MAX_DET:
            capped_images += 1
        for threshold in thresholds:
            # Strict confidence filter, consistent with common YOLO inference
            # filtering. The lowest threshold uses the returned results.
            retained = predictions if threshold == minimum else [
                p for p in predictions if p.confidence > threshold
            ]
            update_counts(counts_by_threshold[threshold], gt, retained)
        if index == 1 or index % 50 == 0 or index == len(files):
            print(f"Processed {index}/{len(files)} images")

    overall_rows, class_rows = [], []
    for threshold in thresholds:
        overall, per_class = summarize(counts_by_threshold[threshold], threshold)
        assert overall["ground_truth"] == total_gt
        overall_rows.append(overall)
        class_rows.extend(per_class)

    # Maximize pooled diagnostic F1; break exact ties in favor of the higher
    # threshold. This selects an operating point, not new model weights.
    def rank(row):
        tp, fp, fn = (row[key] for key in ("true_positives", "false_positives", "false_negatives"))
        return (2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0, row["threshold"])

    best = max(overall_rows, key=rank)
    baseline = compare_day14(overall_rows, args.limit is None)
    duration = round(time.perf_counter() - start, 2)
    metadata = {
        "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
        "dataset_split": "validation", "images_analyzed": len(files),
        "ground_truth_annotations": total_gt,
        "thresholds": thresholds, "inference_confidence": minimum,
        "image_size": IMG_SIZE, "device": "cpu", "match_iou": MATCH_IOU,
        "lower_iou": LOWER_IOU, "nms_iou": NMS_IOU, "max_det": MAX_DET,
        "images_reaching_max_det": capped_images,
        "ultralytics_version": ultralytics.__version__,
        "elapsed_seconds": duration,
        "best_threshold_by_pooled_f1": best,
        "day14_baseline_check": baseline,
        "note": "Fixed-threshold diagnostics on retained post-NMS detections, not mAP. "
                "Threshold selection uses validation data; final test evaluation remains pending. "
                "Prediction caps and NMS can limit the available low-confidence detections.",
    }
    write_csv(run_dir / "confidence_threshold_summary.csv", overall_rows, list(overall_rows[0]))
    write_csv(run_dir / "per_class_confidence_summary.csv", class_rows, list(class_rows[0]))
    (run_dir / "confidence_experiment_settings.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\n=== DAY 15 CONFIDENCE THRESHOLD COMPARISON ===")
    print(f"{'Conf':>6} {'Pred':>8} {'TP':>6} {'FP':>6} {'FN':>6} "
          f"{'Prec %':>8} {'Recall %':>9} {'F1 %':>8} {'Weak R %':>10}")
    for r in overall_rows:
        print(f"{r['threshold']:>6.2f} {r['predictions']:>8} "
              f"{r['true_positives']:>6} {r['false_positives']:>6} "
              f"{r['false_negatives']:>6} {r['precision_percent']:>8.2f} "
              f"{r['recall_percent']:>9.2f} {r['f1_percent']:>8.2f} "
              f"{r['weak_class_recall_percent']:>10.2f}")
    print(f"\nImages analyzed: {len(files)} | Ground truths: {total_gt}")
    print(f"Best tested threshold by pooled F1: {best['threshold']:.2f}")
    print(f"Best pooled F1: {best['f1_percent']:.2f}%")
    print(f"Day 14 baseline check: {baseline['status']}")
    if baseline["status"] == "different":
        print("WARNING: 0.25 counts differ from the original direct-threshold run. "
              "Compare settings and consider direct-threshold verification.")
    if capped_images:
        print(f"WARNING: {capped_images} images reached the {MAX_DET}-prediction cap "
              "at the lowest threshold.")
    if args.limit is None and (len(files) != 810 or total_gt != 1744):
        print("WARNING: expected 810 validation images and 1744 annotations.")
    print(f"Elapsed seconds: {duration}")
    print(f"Reports saved to: {run_dir}")
    print("Confidence threshold analysis completed successfully.")


if __name__ == "__main__":
    main()
