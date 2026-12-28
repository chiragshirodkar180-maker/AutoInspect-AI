"""Day 22: size-stratified weak-class and crack failure diagnostics.

Reuse the Day 14 diagnostic matcher, Day 15 pooled metric definitions, and
Day 21 Day-20/480px inference settings. Analyze validation only, no training.
"""
import argparse
import csv
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from analyze_detection_errors import (
    ROOT, IMAGES, LABELS, NAMES, IMAGE_EXTENSIONS,
    read_ground_truth, read_predictions, match_events, box_iou, save_example,
)
from evaluate_confidence_thresholds import new_counts, summarize

CHECKPOINT = ROOT / "data/processed/training/cpu_pilot_480_20pct_6epochs_scale01/weights/best.pt"
BASELINE = ROOT / "data/processed/evaluation/day21_confidence_optimization"
OUTPUT = ROOT / "data/processed/evaluation/day22_weak_class_failures"
SIZE = 480
THRESHOLDS = (0.01, 0.05, 0.10, 0.20, 0.25)
FIXED = 0.25
MATCH_IOU, LOWER_IOU, NMS_IOU, MAX_DET = 0.50, 0.10, 0.70, 300
COUNTS = (501, 728, 177, 135, 141, 62)
WEAK = (0, 1, 2)
GT_EVENTS = ("true_positive", "classification_error", "localization_error",
             "classification_and_localization_error", "missed_ground_truth")
KEYS = ("ground_truth", "predictions", "true_positives", "false_positives", "false_negatives")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    require(bool(rows), f"No rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def validate_inputs(limit, baseline_dir):
    require(CHECKPOINT.is_file(), f"Missing checkpoint: {CHECKPOINT}")
    require(IMAGES.is_dir() and LABELS.is_dir(), "Missing validation directories.")
    files = sorted(p for p in IMAGES.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    require(len(files) == 810 and len({p.stem for p in files}) == 810,
            "Expected 810 validation images with unique stems.")
    counts = Counter()
    for path in files:
        # Width and height of 1 validate normalized boxes without decoding images.
        for box in read_ground_truth(LABELS / (path.stem + ".txt"), 1, 1):
            counts[box.class_id] += 1
    require(tuple(counts[i] for i in range(6)) == COUNTS,
            f"Unexpected validation class counts: {dict(counts)}")
    if limit is not None:
        require(0 < limit < len(files), "--limit must be between 1 and 809.")
    meta = json.loads((baseline_dir / "experiment_settings.json").read_text(encoding="utf-8-sig"))
    expected = {"dataset_split": "validation", "smoke_test": False,
                "inference_confidence": THRESHOLDS[0], "match_iou": MATCH_IOU,
                "lower_iou": LOWER_IOU, "nms_iou": NMS_IOU,
                "max_det": MAX_DET, "device": "cpu"}
    require(all(meta.get(k) == v for k, v in expected.items()),
            "Day 21 baseline settings differ.")
    case = [r for r in meta["cases"] if r["model"] == "Day 20"
            and int(r["evaluation_resolution"]) == SIZE]
    require(len(case) == 1 and case[0]["images_analyzed"] == 810
            and case[0]["ground_truth_annotations"] == 1744,
            "Missing full Day 20/480px baseline case.")
    require(str(case[0]["checkpoint"]).replace("\\", "/") == CHECKPOINT.relative_to(ROOT).as_posix(),
            "Historical checkpoint path differs.")
    overall, classes = {}, {}
    for filename, target, by_class in (
        ("checkpoint_threshold_comparison.csv", overall, False),
        ("per_class_threshold_comparison.csv", classes, True),
    ):
        for row in read_csv(baseline_dir / filename):
            t = float(row["threshold"])
            if row["model"] != "Day 20" or int(row["evaluation_resolution"]) != SIZE or t not in THRESHOLDS:
                continue
            key = (t, int(row["class_id"])) if by_class else t
            require(key not in target, f"Duplicate baseline row: {key}")
            if by_class:
                require(row["class"] == NAMES[key[1]], "Baseline class mapping differs.")
            target[key] = {k: int(row[k]) for k in KEYS}
            x = target[key]
            require(x["ground_truth"] == x["true_positives"] + x["false_negatives"]
                    and x["predictions"] == x["true_positives"] + x["false_positives"],
                    "Baseline counts do not reconcile.")
    require(set(overall) == set(THRESHOLDS)
            and set(classes) == {(t, c) for t in THRESHOLDS for c in range(6)},
            "Incomplete Day 21 baseline.")
    for t in THRESHOLDS:
        require(all(classes[t, c]["ground_truth"] == COUNTS[c] for c in range(6))
                and all(overall[t][k] == sum(classes[t, c][k] for c in range(6)) for k in KEYS),
                "Day 21 class totals mismatch.")
    return (files if limit is None else files[:limit]), overall, classes


def geometry(box, width, height):
    x1, y1, x2, y2 = box.xyxy
    scale = min(SIZE / width, SIZE / height)
    bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
    area = bw * bh
    return {"projected_width": bw, "projected_height": bh,
            "projected_area": area, "projected_short_side": min(bw, bh),
            "small": int(area < 1024), "thin": int(min(bw, bh) < 16)}


def overlaps(box, predictions):
    best_any, best_same = 0.0, 0.0
    for p in predictions:
        value = box_iou(box.xyxy, p.xyxy)
        best_any = max(best_any, value)
        if p.class_id == box.class_id:
            best_same = max(best_same, value)
    return best_any, best_same


def update_counts(counts, gt, preds, events):
    for e in events:
        g = gt[e.gt_index] if e.gt_index is not None else None
        p = preds[e.pred_index] if e.pred_index is not None else None
        if g is not None:
            counts[g.class_id]["gt"] += 1
        if p is not None:
            counts[p.class_id]["pred"] += 1
        if e.error_type == "true_positive":
            counts[g.class_id]["tp"] += 1
        else:
            if g is not None:
                counts[g.class_id]["fn"] += 1
            if p is not None:
                counts[p.class_id]["fp"] += 1


def group_summary(group_name, group_rows, threshold, stratification, bucket):
    hist = Counter(r["event"] for r in group_rows)
    n, tp = len(group_rows), hist["true_positive"]
    return {"threshold": threshold, "class_group": group_name,
            "stratification": stratification, "bucket": bucket,
            "ground_truth": n, "true_positives": tp, "false_negatives": n-tp,
            "recall_percent": round(100 * tp/n, 4) if n else "",
            **{kind: hist[kind] for kind in GT_EVENTS[1:]}}


def summarize_sizes(rows):
    summaries = []
    for t in THRESHOLDS:
        subset = [r for r in rows if r["threshold"] == t]
        for name, ids in [(name, (i,)) for i, name in enumerate(NAMES)] + [
            ("weak classes", WEAK), ("all classes", tuple(range(6)))
        ]:
            group = [r for r in subset if r["class_id"] in ids]
            summaries.append(group_summary(name, group, t, "overall", "all"))
            for key, labels in (("small", ("area >= 1024", "area < 1024")),
                                ("thin", ("short side >= 16", "short side < 16"))):
                for flag, label in enumerate(labels):
                    bucket = [r for r in group if r[key] == flag]
                    summaries.append(group_summary(name, bucket, t, key, label))
    return summaries


def crack_transitions(rows):
    """Track the same GT across thresholds; do not infer hidden pre-NMS predictions."""
    by_gt = {}
    for r in rows:
        if r["class_id"] == 2:
            by_gt.setdefault((r["image"], r["gt_index"]), {})[r["threshold"]] = r
    out = []
    for (image, idx), records in sorted(by_gt.items()):
        require(set(records) == set(THRESHOLDS), "Incomplete crack threshold records.")
        base = records[FIXED]
        recovered = [t for t in THRESHOLDS if records[t]["event"] == "true_positive"]
        out.append({"image": image, "gt_index": idx,
                    "projected_area": base["projected_area"],
                    "projected_short_side": base["projected_short_side"],
                    "small": base["small"], "thin": base["thin"],
                    **{f"event_{t:.2f}": records[t]["event"] for t in THRESHOLDS},
                    "highest_tested_correct_confidence": max(recovered) if recovered else "",
                    "best_any_iou_at_0.01": records[0.01]["best_any_iou"],
                    "best_same_class_iou_at_0.01": records[0.01]["best_same_class_iou"]})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, help="Smoke test on first N sorted validation images.")
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE)
    args = parser.parse_args()
    files, baseline_overall, baseline_classes = validate_inputs(args.limit, args.baseline_dir)
    print("===== AUTOINSPECT AI - DAY 22 =====")
    print("Validation verified: 810 images, 1744 annotations; crack: 177.")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"CPU | Evaluation {SIZE}px | Thresholds {THRESHOLDS}")
    print("Diagnostic size: area < 1024 px^2; thin: shorter side < 16 px.")
    print(f"Images requested: {len(files)} | Day 21 baseline reports verified.")
    if args.dry_run:
        print("Dry run completed successfully! No inference or training was performed.")
        return

    import cv2
    import ultralytics
    from ultralytics import YOLO

    model = YOLO(str(CHECKPOINT))
    require(len(model.names) == 6 and tuple(str(model.names[i]).lower().replace("_", " ").strip()
            for i in range(6)) == NAMES, "Unexpected checkpoint class mapping.")
    output = OUTPUT if args.limit is None else OUTPUT.with_name(OUTPUT.name + "_smoke")
    if output.exists():
        output = output.with_name(f"{output.name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    output.mkdir(parents=True, exist_ok=False)
    examples = output / "crack_examples"
    examples.mkdir()
    counts = {t: new_counts() for t in THRESHOLDS}
    rows = []
    sampled = Counter()
    capped = 0
    started = time.perf_counter()

    for i, path in enumerate(files, 1):
        result = model.predict(source=str(path), imgsz=SIZE, conf=THRESHOLDS[0],
                               iou=NMS_IOU, max_det=MAX_DET, device="cpu",
                               verbose=False, save=False)[0]
        height, width = result.orig_shape
        gt = read_ground_truth(LABELS / (path.stem + ".txt"), width, height)
        preds = read_predictions(result)
        capped += int(len(preds) >= MAX_DET)
        sizes = [geometry(g, width, height) for g in gt]
        for t in THRESHOLDS:
            retained = preds if t == THRESHOLDS[0] else [p for p in preds if p.confidence > t]
            events = match_events(gt, retained, MATCH_IOU, LOWER_IOU)
            update_counts(counts[t], gt, retained, events)
            seen = set()
            for event in events:
                idx = event.gt_index
                if idx is None:
                    continue
                require(idx not in seen, "Duplicate ground truth assignment.")
                seen.add(idx)
                g = gt[idx]
                p = retained[event.pred_index] if event.pred_index is not None else None
                any_iou, same_iou = overlaps(g, retained)
                example = ""
                if g.class_id == 2 and t in (0.20, FIXED):
                    key = (t, event.error_type)
                    if sampled[key] < 3:
                        sampled[key] += 1
                        file = examples / f"conf_{t:.2f}_{event.error_type}_{sampled[key]:02d}.jpg"
                        save_example(cv2, result, event, gt, retained, file, path.name)
                        example = file.relative_to(output).as_posix()
                rows.append({"image": path.name, "gt_index": idx, "class_id": g.class_id,
                             "class": NAMES[g.class_id], "threshold": t,
                             "image_width": width, "image_height": height,
                             "gt_xyxy": json.dumps(g.xyxy),
                             **sizes[idx], "event": event.error_type,
                             "paired_prediction_class": NAMES[p.class_id] if p else "",
                             "paired_prediction_confidence": p.confidence if p else "",
                             "event_iou_or_overlap": event.iou,
                             "best_any_iou": any_iou, "best_same_class_iou": same_iou,
                             "example_image": example})
            require(len(seen) == len(gt), "Ground truth assignment incomplete.")
        if i == 1 or i % 50 == 0 or i == len(files):
            print(f"Processed {i}/{len(files)}")

    overall, classes, differences = [], [], []
    for t in THRESHOLDS:
        a, b = summarize(counts[t], t)
        overall.append(a)
        classes.extend(b)
        current_rows = [r for r in rows if r["threshold"] == t]
        require(len(current_rows) == a["ground_truth"]
                and sum(r["event"] == "true_positive" for r in current_rows) == a["true_positives"],
                "Per-annotation totals do not reconcile.")
        if args.limit is None:
            for r, old, label in [(a, baseline_overall[t], "overall")] + [
                (r, baseline_classes[t, r["class_id"]], r["class"]) for r in b]:
                for k in KEYS:
                    if r[k] != old[k]:
                        differences.append({"threshold": t, "class": label, "metric": k,
                                            "day21": old[k], "day22": r[k]})
    sizes = summarize_sizes(rows)
    transitions = crack_transitions(rows)
    status = "not_checked_smoke" if args.limit is not None else ("different" if differences else "match")
    save_csv(output / "ground_truth_details.csv", rows)
    save_csv(output / "size_stratified_recall.csv", sizes)
    save_csv(output / "threshold_summary.csv", overall)
    save_csv(output / "per_class_threshold_summary.csv", classes)
    if transitions:
        save_csv(output / "crack_threshold_transitions.csv", transitions)
    metadata = {"checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
                "dataset_split": "validation", "smoke_test": args.limit is not None,
                "images_analyzed": len(files), "ground_truth_annotations": overall[0]["ground_truth"],
                "evaluation_resolution": SIZE, "thresholds": THRESHOLDS,
                "inference_confidence": THRESHOLDS[0], "match_iou": MATCH_IOU,
                "lower_iou": LOWER_IOU, "nms_iou": NMS_IOU, "max_det": MAX_DET,
                "device": "cpu", "ultralytics_version": ultralytics.__version__,
                "small_area_threshold": 1024, "thin_short_side_threshold": 16,
                "images_reaching_max_det": capped, "baseline_check": status,
                "baseline_differences": differences,
                "elapsed_seconds": round(time.perf_counter()-started, 2),
                "note": "Size strata are projected diagnostic GT geometry, not COCO size AP. "
                        "Best overlaps are independent of one-to-one pairing. "
                        "Only retained post-NMS predictions are available."}
    (output / "experiment_settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\n===== CRACK RECALL BY CONFIDENCE =====")
    for r in classes:
        if r["class_id"] == 2:
            print(f"Conf {r['threshold']:.2f} | TP {r['true_positives']}/{r['ground_truth']} | "
                  f"Recall {r['recall_percent']:.2f}% | FP {r['false_positives']}")
    print("\n===== SIZE-STRATIFIED WEAK-CLASS RECALL (CONF 0.25) =====")
    for r in sizes:
        if r["threshold"] == FIXED and r["class_group"] in ("dent", "scratch", "crack"):
            recall = f"{r['recall_percent']:.2f}%" if r["recall_percent"] != "" else "N/A"
            print(f"{r['class_group']:8} | {r['bucket']:17} | "
                  f"TP {r['true_positives']}/{r['ground_truth']} | Recall {recall}")
    print("\n===== CRACK FAILURE BREAKDOWN (CONF 0.25) =====")
    crack = next(r for r in sizes if r["threshold"] == FIXED and r["class_group"] == "crack"
                 and r["stratification"] == "overall")
    for k in GT_EVENTS:
        print(f"{k}: {crack['true_positives'] if k == 'true_positive' else crack[k]}")
    print(f"Historical Day 21 baseline check: {status}")
    print(f"Images reaching max detections: {capped}")
    print(f"Reports saved to: {output}")
    if status == "different":
        raise RuntimeError("Day 21 counts differ; inspect experiment_settings.json before interpretation.")
    print("Weak-class failure analysis completed successfully!")


if __name__ == "__main__":
    main()
