"""Day 21 - Controlled confidence optimization for Day 18 and Day 20."""

import argparse
import csv
import json
import time
from datetime import datetime

import compare_detection_diagnostics as diag


ROOT = diag.ROOT

CHECKPOINTS = {
    "Day 18": ROOT / (
        "data/processed/training/"
        "cpu_pilot_480_20pct_6epochs/weights/best.pt"
    ),
    "Day 20": ROOT / (
        "data/processed/training/"
        "cpu_pilot_480_20pct_6epochs_scale01/weights/best.pt"
    ),
}

OUTPUT = ROOT / (
    "data/processed/evaluation/day21_confidence_optimization"
)

RESOLUTIONS = diag.RESOLUTIONS
THRESHOLDS = diag.THRESHOLDS
FIXED_CONF = diag.FIXED_CONF


def historical_check(rows, smoke):
    """Verify Day 18 results against the Day 19 diagnostic reports."""

    if smoke:
        return {"status": "not_checked_smoke"}

    baseline = ROOT / (
        "data/processed/evaluation/day19_detection_diagnostics"
    )

    report = baseline / "checkpoint_threshold_comparison.csv"
    settings = baseline / "experiment_settings.json"

    if not report.is_file() or not settings.is_file():
        return {"status": "historical_files_missing"}

    metadata = json.loads(
        settings.read_text(encoding="utf-8-sig")
    )

    expected = {
        "dataset_split": "validation",
        "smoke_test": False,
        "thresholds": list(THRESHOLDS),
        "match_iou": diag.MATCH_IOU,
        "lower_iou": diag.LOWER_IOU,
        "nms_iou": diag.NMS_IOU,
        "max_det": diag.MAX_DET,
        "device": "cpu",
    }

    if any(metadata.get(k) != v for k, v in expected.items()):
        return {"status": "historical_settings_differ"}

    with report.open(newline="", encoding="utf-8-sig") as f:
        old = {
            (
                int(r["evaluation_resolution"]),
                float(r["threshold"]),
            ): r
            for r in csv.DictReader(f)
            if r["model"] == "Day 18"
        }

    differences = []
    checked = 0

    for row in rows:
        if row["model"] != "Day 18":
            continue

        key = (
            row["evaluation_resolution"],
            row["threshold"],
        )

        if key not in old:
            return {"status": "historical_rows_missing"}

        checked += 1

        for metric in ("ground_truth", *diag.COUNT_KEYS):
            previous = int(old[key][metric])
            current = int(row[metric])

            if previous != current:
                differences.append({
                    "resolution": key[0],
                    "threshold": key[1],
                    "metric": metric,
                    "day19": previous,
                    "day21": current,
                })

    return {
        "status": "different" if differences else "match",
        "operating_points_checked": checked,
        "differences": differences,
    }


def build_fixed_comparison(rows):

    fixed = [
        row for row in rows
        if row["threshold"] == FIXED_CONF
    ]

    index = {
        (row["model"], row["evaluation_resolution"]): row
        for row in fixed
    }

    metrics = (
        "precision_percent",
        "recall_percent",
        "f1_percent",
        "weak_class_recall_percent",
    )

    changes = []

    for size in RESOLUTIONS:
        old = index["Day 18", size]
        new = index["Day 20", size]

        for metric in metrics:
            changes.append({
                "evaluation_resolution": size,
                "threshold": FIXED_CONF,
                "metric": metric,
                "day18_percent": old[metric],
                "day20_percent": new[metric],
                "change_percentage_points": round(
                    new[metric] - old[metric], 4
                ),
            })

    return fixed, changes


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify inputs without inference."
    )

    parser.add_argument(
        "--limit",
        type=int,
        help="Smoke test on the first N validation images."
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")

    # Reuse Day 19 functions with the Day 21 checkpoints.
    # The original Day 19 script remains unchanged on disk.
    diag.CHECKPOINTS = CHECKPOINTS

    files = diag.validate_inputs(args.limit)

    print("===== AUTOINSPECT AI - DAY 21 =====")
    print("Controlled Confidence Optimization")

    for day, path in CHECKPOINTS.items():
        print(f"{day}: {path}")

    print("Validation dataset verified.")
    print(f"Images per case: {len(files)}")
    print(f"Resolutions: {RESOLUTIONS}")
    print(f"Confidence thresholds: {THRESHOLDS}")
    print(f"Match IoU: {diag.MATCH_IOU}")
    print("Device: CPU")

    if args.dry_run:
        print("Dry run completed successfully!")
        print("No inference or training was performed.")
        return

    import cv2
    import ultralytics
    from ultralytics import YOLO

    run_dir = OUTPUT

    if args.limit is not None:
        run_dir = OUTPUT.with_name(OUTPUT.name + "_smoke")

    if run_dir.exists():
        run_dir = run_dir.with_name(
            f"{run_dir.name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        )

    run_dir.mkdir(parents=True, exist_ok=False)

    overall = []
    classes = []
    errors = []
    fixed_events = []
    cases = []

    start = time.perf_counter()

    for day in CHECKPOINTS:

        for size in RESOLUTIONS:

            a, b, c, d, e = diag.evaluate_case(
                day, size, files, run_dir, YOLO, cv2
            )

            overall.extend(a)
            classes.extend(b)
            errors.extend(c)
            fixed_events.extend(d)
            cases.append(e)

    if len({
        case["ground_truth_annotations"] for case in cases
    }) != 1:
        raise ValueError("Ground-truth totals differ.")

    if args.limit is None:
        if cases[0]["ground_truth_annotations"] != 1744:
            raise ValueError("Unexpected annotation count.")

    fixed, changes = build_fixed_comparison(overall)

    best = [
        max(
            (
                row for row in overall
                if row["model"] == day
                and row["evaluation_resolution"] == size
            ),
            key=diag.rank
        )
        for day in CHECKPOINTS
        for size in RESOLUTIONS
    ]

    baseline = historical_check(
        overall, args.limit is not None
    )

    reports = (
        ("checkpoint_threshold_comparison.csv", overall),
        ("per_class_threshold_comparison.csv", classes),
        ("error_type_comparison.csv", errors),
        ("fixed_threshold_comparison.csv", fixed),
        ("fixed_threshold_effect.csv", changes),
        ("best_operating_points.csv", best),
    )

    for filename, rows in reports:
        diag.write_csv(
            run_dir / filename,
            rows,
            list(rows[0])
        )

    diag.write_csv(
        run_dir / "fixed_threshold_error_events.csv",
        fixed_events,
        [
            "model",
            "evaluation_resolution",
            "image",
            "threshold",
            "error_type",
            "ground_truth_class",
            "predicted_class",
            "confidence",
            "iou_or_best_overlap",
            "ground_truth_box_xyxy",
            "prediction_box_xyxy",
            "example_image",
        ]
    )

    metadata = {
        "dataset_split": "validation",
        "smoke_test": args.limit is not None,
        "thresholds": list(THRESHOLDS),
        "inference_confidence": THRESHOLDS[0],
        "fixed_comparison_threshold": FIXED_CONF,
        "match_iou": diag.MATCH_IOU,
        "lower_iou": diag.LOWER_IOU,
        "nms_iou": diag.NMS_IOU,
        "max_det": diag.MAX_DET,
        "device": "cpu",
        "ultralytics_version": ultralytics.__version__,
        "training_scale": {
            "Day 18": 0.5,
            "Day 20": 0.1,
        },
        "cases": cases,
        "historical_baseline_check": baseline,
        "elapsed_seconds": round(
            time.perf_counter() - start, 2
        ),
        "note": (
            "Fixed-confidence diagnostic metrics, not mAP. "
            "Thresholds are selected on validation only."
        ),
    }

    (run_dir / "experiment_settings.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print("\n===== FIXED CONFIDENCE COMPARISON =====")

    for row in fixed:
        print(
            f"{row['model']} / "
            f"{row['evaluation_resolution']}px | "
            f"TP {row['true_positives']} | "
            f"FP {row['false_positives']} | "
            f"FN {row['false_negatives']} | "
            f"P {row['precision_percent']:.2f}% | "
            f"R {row['recall_percent']:.2f}% | "
            f"F1 {row['f1_percent']:.2f}% | "
            f"Weak R {row['weak_class_recall_percent']:.2f}%"
        )

    print("\n===== BEST TESTED OPERATING POINTS =====")

    for row in best:
        print(
            f"{row['model']} / "
            f"{row['evaluation_resolution']}px | "
            f"Conf {row['threshold']:.2f} | "
            f"F1 {row['f1_percent']:.2f}% | "
            f"Weak recall "
            f"{row['weak_class_recall_percent']:.2f}%"
        )

    print(
        f"\nHistorical Day 19 baseline check: "
        f"{baseline['status']}"
    )

    if baseline["status"] == "different":
        print(
            "WARNING: Historical results differ. "
            "Inspect the differences before interpretation."
        )

    print(f"Reports saved to: {run_dir}")
    print("Controlled confidence optimization completed successfully!")


if __name__ == "__main__":
    main()