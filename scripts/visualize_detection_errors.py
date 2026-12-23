"""Day 14: visualize CSV diagnostics without running inference or training."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without opening GUI windows.
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "data/processed/evaluation/day14_errors"
CLASSES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
EVENTS = (
    ("missed_ground_truth", "Missed ground truth"),
    ("classification_and_localization_error", "Classification + localization"),
    ("unmatched_prediction", "Unmatched prediction"),
    ("classification_error", "Classification error"),
    ("extra_overlapping_prediction", "Extra overlapping prediction"),
    ("localization_error", "Localization error"),
)
BLUE = "#2563eb"
TEAL = "#0f9d91"
ORANGE = "#e07a32"
RED = "#d64c4c"
INK = "#17324d"
GRAY = "#64748b"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def load_reports(run_dir):
    """Verify that the per-class and overall CSV reports agree."""
    rows = read_csv(run_dir / "per_class_error_summary.csv")
    overall_rows = read_csv(run_dir / "overall_error_summary.csv")
    settings = json.loads((run_dir / "diagnostic_settings.json").read_text(encoding="utf-8"))
    if len(overall_rows) != 1:
        raise ValueError("Expected exactly one overall summary row.")
    by_class = {r["class"]: r for r in rows}
    if len(rows) != len(CLASSES) or set(by_class) != set(CLASSES):
        raise ValueError("Expected one summary row per CarDD class.")
    fields = ("ground_truth", "predictions", "true_positives",
              "false_positives", "false_negatives")
    records = []
    for name in CLASSES:
        raw = by_class[name]
        r = {"class": name, **{key: int(raw[key]) for key in fields}}
        if any(r[key] < 0 for key in fields):
            raise ValueError(f"Negative count for {name}")
        if r["ground_truth"] != r["true_positives"] + r["false_negatives"]:
            raise ValueError(f"Ground-truth count mismatch for {name}")
        if r["predictions"] != r["true_positives"] + r["false_positives"]:
            raise ValueError(f"Prediction count mismatch for {name}")
        # Derive percentages from counts to avoid rounding errors.
        tp = r["true_positives"]
        r["precision"] = 100 * tp / r["predictions"] if r["predictions"] else None
        r["recall"] = 100 * tp / r["ground_truth"] if r["ground_truth"] else None
        r["missed"] = 100 - r["recall"] if r["recall"] is not None else None
        records.append(r)
    total = {key: int(overall_rows[0][key]) for key in fields}
    if any(total[key] != sum(r[key] for r in records) for key in fields):
        raise ValueError("Overall and per-class totals do not agree.")
    for key, _ in EVENTS:
        total[key] = int(overall_rows[0][key])
        if total[key] < 0:
            raise ValueError(f"Negative event count: {key}")
    paired = sum(total[key] for key in (
        "classification_error", "localization_error", "classification_and_localization_error"
    ))
    if total["false_positives"] != paired + total["extra_overlapping_prediction"] + total["unmatched_prediction"]:
        raise ValueError("False positive event counts do not reconcile.")
    if total["false_negatives"] != paired + total["missed_ground_truth"]:
        raise ValueError("False negative event counts do not reconcile.")
    total["images_analyzed"] = int(overall_rows[0]["images_analyzed"])
    return records, total, settings


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 17,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def setup_figure(title, subtitle, footnote, figsize=(12, 6.8)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(top=0.81, bottom=0.23, left=0.10, right=0.95)
    fig.suptitle(title, x=0.10, y=0.95, ha="left", fontsize=21, weight="bold")
    fig.text(0.10, 0.885, subtitle, fontsize=11, color=GRAY)
    fig.text(0.10, 0.035, footnote, fontsize=10, color=GRAY, wrap=True)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"Saved: {path.name}")


def labels(records):
    return [r["class"].replace(" ", "\n") for r in records]


def bar_labels(ax, bars, fmt="%d", fontsize=9):
    ax.bar_label(bars, fmt=fmt, padding=3, fontsize=fontsize, color=INK)


def plot_precision_recall(records, output, subtitle):
    fig, ax = setup_figure(
        "AutoInspect AI - Class-wise Precision & Recall", subtitle,
        "* N/A means there were no predictions (precision) or no ground truths (recall) for that class. "
        "These are fixed-threshold diagnostics, not mAP."
    )
    x = np.arange(len(records))
    precision = [r["precision"] if r["precision"] is not None else 0 for r in records]
    recall = [r["recall"] if r["recall"] is not None else 0 for r in records]
    left = ax.bar(x - 0.19, precision, 0.38, label="Precision", color=BLUE)
    right = ax.bar(x + 0.19, recall, 0.38, label="Recall", color=TEAL)
    for bars, metric in ((left, "precision"), (right, "recall")):
        text_labels = [
            "N/A*" if r[metric] is None else f"{r[metric]:.2f}%"
            for r in records
        ]
        ax.bar_label(bars, labels=text_labels, padding=3, fontsize=9, color=INK)
    ax.set_xticks(x, labels(records))
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 110)
    ax.legend(loc="upper left", ncols=2, frameon=False)
    save(fig, output / "class_precision_recall.png")


def plot_detection_counts(records, output, subtitle):
    fig, ax = setup_figure(
        "AutoInspect AI - Class-wise Detection Counts", subtitle,
        "TP + FN = ground truth. TP + FP = predictions. A paired classification or localization "
        "error contributes both one false positive and one false negative."
    )
    x = np.arange(len(records))
    for j, (field, name, color) in enumerate((
        ("true_positives", "True positives", TEAL),
        ("false_positives", "False positives", ORANGE),
        ("false_negatives", "False negatives", RED),
    )):
        bars = ax.bar(x + (j - 1) * 0.25, [r[field] for r in records], 0.25, label=name, color=color)
        bar_labels(ax, bars, fontsize=9)
    ax.set_xticks(x, labels(records))
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(r[k] for r in records for k in ("true_positives", "false_positives", "false_negatives")) * 1.18 or 1)
    ax.legend(loc="upper left", ncols=3, frameon=False)
    save(fig, output / "class_detection_counts.png")


def plot_error_distribution(total, output, subtitle):
    fig, ax = setup_figure(
        "AutoInspect AI - Detection Error Distribution", subtitle,
        "These are diagnostic event counts, not a partition of false positives alone. "
        "Paired classification/localization errors count once here and contribute both FP and FN."
    )
    fig.subplots_adjust(left=0.30, bottom=0.22, right=0.94, top=0.81)
    ordered = sorted(EVENTS, key=lambda pair: total[pair[0]], reverse=True)
    values = [total[key] for key, _ in ordered]
    bars = ax.barh([name for _, name in ordered], values,
                   color=[RED if key == "missed_ground_truth" else BLUE for key, _ in ordered])
    ax.invert_yaxis()
    ax.grid(False)
    ax.grid(axis="x", color="#e2e8f0")
    ax.set_xlabel("Number of diagnostic events")
    ax.set_xlim(0, max(values, default=0) * 1.15 or 1)
    bar_labels(ax, bars)
    save(fig, output / "error_distribution.png")


def plot_missed_damage(records, output, subtitle):
    fig, ax = setup_figure(
        "AutoInspect AI - Missed Damage by Class", subtitle,
        "Missed percentage = false negatives / ground-truth annotations. "
        "Includes both unmatched ground truths and incorrectly classified or localized matches."
    )
    x = np.arange(len(records))
    rates = [r["missed"] if r["missed"] is not None else 0 for r in records]
    bars = ax.bar(x, rates, width=0.56, color=RED)
    bar_labels(ax, bars, "%.2f%%", 10)
    ax.set_xticks(x, labels(records))
    ax.set_ylabel("Ground truths not correctly detected (%)")
    ax.set_ylim(0, 110)
    save(fig, output / "missed_damage_percentage.png")


def plot_gt_predictions(records, output, subtitle):
    fig, ax = setup_figure(
        "AutoInspect AI - Ground Truth vs Predictions", subtitle,
        "Prediction counts include both correct and incorrect detections. "
        "A high predicted count does not establish accurate detection."
    )
    x = np.arange(len(records))
    left = ax.bar(x - 0.19, [r["ground_truth"] for r in records], 0.38,
                  label="Ground-truth annotations", color=TEAL)
    right = ax.bar(x + 0.19, [r["predictions"] for r in records], 0.38,
                   label="Model predictions", color=BLUE)
    bar_labels(ax, left)
    bar_labels(ax, right)
    ax.set_xticks(x, labels(records))
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(max(r["ground_truth"], r["predictions"]) for r in records) * 1.18 or 1)
    ax.legend(loc="upper left", ncols=2, frameon=False)
    save(fig, output / "ground_truth_vs_predictions.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN,
                        help="Directory containing the Day 14 error analysis CSV files")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    records, total, settings = load_reports(run_dir)
    output = run_dir / "charts"
    output.mkdir(parents=True, exist_ok=True)
    configure_style()
    subtitle = (f"Validation: {total['images_analyzed']} images, {total['ground_truth']:,} annotations"
                f" | {settings['image_size']} px | Confidence {settings['confidence_threshold']:.2f}"
                f" | Match IoU {settings['match_iou']:.2f}")
    print("=== DAY 14 DETECTION ERROR VISUALIZATION ===")
    plot_precision_recall(records, output, subtitle)
    plot_detection_counts(records, output, subtitle)
    plot_error_distribution(total, output, subtitle)
    plot_missed_damage(records, output, subtitle)
    plot_gt_predictions(records, output, subtitle)
    print(f"\n5 charts saved to: {output}")
    print("Detection error visualization completed successfully.")


if __name__ == "__main__":
    main()
