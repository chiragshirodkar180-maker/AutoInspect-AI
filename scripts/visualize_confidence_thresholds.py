"""Day 15 - Visualize confidence threshold diagnostics for AutoInspect AI.

Reads generated CSV reports. No inference, training, or test data is used.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "data/processed/evaluation/day15_confidence"
CLASSES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
FIELDS = ("ground_truth", "predictions", "true_positives", "false_positives", "false_negatives")
BLUE, TEAL, AMBER, RED, INK, GRAY = (
    "#2563eb", "#0f9185", "#d97706", "#dc4c4c", "#17324d", "#64748b"
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def record(raw):
    row = {"threshold": float(raw["threshold"]), **{key: int(raw[key]) for key in FIELDS}}
    t = row["threshold"]
    if not 0 < t < 1 or any(row[k] < 0 for k in FIELDS):
        raise ValueError(f"Invalid threshold or negative count: {row}")
    tp, fp, fn = (row[k] for k in ("true_positives", "false_positives", "false_negatives"))
    if row["predictions"] != tp + fp or row["ground_truth"] != tp + fn:
        raise ValueError(f"Counts do not reconcile: {row}")
    row["precision"] = 100 * tp / (tp + fp) if tp + fp else 0.0
    row["recall"] = 100 * tp / (tp + fn) if tp + fn else 0.0
    row["f1"] = 200 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    for key in ("precision", "recall", "f1"):
        if abs(float(raw[key + "_percent"]) - row[key]) > 0.00011:
            raise ValueError(f"CSV percentage mismatch at threshold {t}: {key}")
    return row


def load_reports(run):
    raw_overall = read_csv(run / "confidence_threshold_summary.csv")
    raw_classes = read_csv(run / "per_class_confidence_summary.csv")
    settings = json.loads((run / "confidence_experiment_settings.json").read_text(encoding="utf-8"))
    if settings["dataset_split"] != "validation":
        raise ValueError("Expected validation diagnostics.")
    overall = sorted((record(raw) for raw in raw_overall), key=lambda r: r["threshold"])
    thresholds = [r["threshold"] for r in overall]
    if not thresholds or len(set(thresholds)) != len(thresholds):
        raise ValueError("Missing or duplicate threshold rows.")
    if thresholds != sorted(float(t) for t in settings["thresholds"]):
        raise ValueError("Thresholds in CSV and experiment settings disagree.")
    by_class = {}
    for raw in raw_classes:
        row = record(raw)
        name = raw["class"]
        class_id = int(raw["class_id"])
        if not 0 <= class_id < len(CLASSES) or CLASSES[class_id] != name:
            raise ValueError(f"Unexpected class mapping: {name} ({class_id})")
        key = (row["threshold"], name)
        if key in by_class:
            raise ValueError(f"Duplicate per-class row: {key}")
        by_class[key] = row
    if set(by_class) != {(t, c) for t in thresholds for c in CLASSES}:
        raise ValueError("Missing or unexpected per-class rows.")
    raw_for_t = {float(r["threshold"]): r for r in raw_overall}
    for row in overall:
        t = row["threshold"]
        group = [by_class[t, c] for c in CLASSES]
        if row["ground_truth"] != int(settings["ground_truth_annotations"]):
            raise ValueError("Ground-truth count differs from experiment settings.")
        if any(sum(r[k] for r in group) != row[k] for k in FIELDS):
            raise ValueError(f"Class totals disagree with overall counts at {t}.")
        weak = group[:3]
        weak_tp = sum(r["true_positives"] for r in weak)
        weak_gt = sum(r["ground_truth"] for r in weak)
        row["weak_recall"] = 100 * weak_tp / weak_gt if weak_gt else 0.0
        raw = raw_for_t[t]
        if (int(raw["weak_class_true_positives"]) != weak_tp or
                int(raw["weak_class_ground_truth"]) != weak_gt or
                abs(float(raw["weak_class_recall_percent"]) - row["weak_recall"]) > 0.00011):
            raise ValueError(f"Weak-class totals disagree at {t}.")
    for c in CLASSES:
        if len({by_class[t, c]["ground_truth"] for t in thresholds}) != 1:
            raise ValueError(f"Ground truth changed across thresholds for {c}.")
    return overall, by_class, settings


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def figure(title, subtitle, footer, size=(11, 6.5)):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=.11, right=.96, bottom=.19, top=.80)
    fig.suptitle("AutoInspect AI - " + title, x=.08, y=.96, ha="left",
                 fontsize=21, weight="bold")
    fig.text(.08, .88, subtitle, color=GRAY, fontsize=10.5)
    fig.text(.08, .045, footer, color=GRAY, fontsize=10, wrap=True)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8f0", linewidth=.8)
    return fig, ax


def save(fig, output, name):
    fig.savefig(output / name, dpi=180, bbox_inches="tight", pad_inches=.25)
    plt.close(fig)
    print(f"Saved: {name}")


def threshold_label(t):
    return f"{t:.4g}"


def threshold_axis(ax, thresholds):
    # Equally spaced categories, not a continuous numeric x-axis.
    ax.set_xticks(range(len(thresholds)), [threshold_label(t) for t in thresholds])
    ax.set_xlabel("Tested confidence threshold (discrete settings)")


def overall_metrics(rows, output, subtitle, best):
    fig, ax = figure("Confidence threshold metrics", subtitle,
                     "Pooled fixed-threshold precision, recall and F1; not mAP. "
                     "F1 selection is on validation data only.")
    ts = [r["threshold"] for r in rows]
    x = np.arange(len(rows))
    for key, label, color in (("precision", "Precision", BLUE),
                              ("recall", "Recall", TEAL), ("f1", "F1", AMBER)):
        ax.plot(x, [r[key] for r in rows], marker="o", linewidth=2.3, label=label, color=color)
    pos = ts.index(best["threshold"])
    ax.scatter([pos], [best["f1"]], s=120, facecolor="white", edgecolor=AMBER,
               linewidth=2.5, zorder=5)
    ax.annotate(f"Best tested F1: {best['f1']:.2f}%", (pos, best["f1"]),
                xytext=(-8, -25), textcoords="offset points", ha="right" if pos else "left",
                color=AMBER, weight="bold")
    ax.set_ylim(0, max(10, max(r[k] for r in rows for k in ("precision", "recall", "f1")) * 1.22))
    ax.set_ylabel("Percentage (%)")
    threshold_axis(ax, ts)
    ax.legend(loc="upper center", ncols=3, frameon=False)
    save(fig, output, "confidence_threshold_metrics.png")


def count_chart(rows, output, subtitle):
    fig, ax = figure("Detection counts by threshold", subtitle,
                     "Log-like vertical scale keeps large and small counts visible, including zero. "
                     "TP + FP = predictions; TP + FN = ground truth.")
    ts = [r["threshold"] for r in rows]
    x = np.arange(len(rows))
    for key, label, color in (("true_positives", "True positives", TEAL),
                               ("false_positives", "False positives", RED),
                               ("false_negatives", "False negatives", AMBER)):
        ax.plot(x, [r[key] for r in rows], marker="o", linewidth=2.3, label=label, color=color)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Annotation / prediction counts (symlog scale)")
    threshold_axis(ax, ts)
    ax.legend(loc="upper right", frameon=False)
    save(fig, output, "confidence_detection_counts.png")


def tradeoff(rows, output, subtitle, best):
    fig, ax = figure("Precision-recall operating points", subtitle,
                     "Each point is one tested threshold; the dotted line only connects those points. "
                     "This diagnostic plot is not an AP or mAP curve.")
    recall = [r["recall"] for r in rows]
    precision = [r["precision"] for r in rows]
    ax.plot(recall, precision, linestyle=":", color=GRAY)
    ax.scatter(recall, precision, s=68, color=BLUE, zorder=3)
    for r in rows:
        ax.annotate(threshold_label(r["threshold"]), (r["recall"], r["precision"]),
                    xytext=(9, 0), textcoords="offset points",
                    va="center", fontsize=9)
    ax.scatter([best["recall"]], [best["precision"]], s=175, facecolor="none",
               edgecolor=AMBER, linewidth=2.5, label="Best tested pooled F1", zorder=4)
    ax.set_xlim(0, max(5, max(recall) * 1.20))
    ax.set_ylim(0, max(5, max(precision) * 1.20))
    ax.grid(color="#e2e8f0")
    ax.set_xlabel("Pooled recall (%)")
    ax.set_ylabel("Pooled precision (%)")
    ax.legend(loc="upper right", frameon=False)
    save(fig, output, "confidence_precision_recall_tradeoff.png")


def weak_recall(rows, by_class, output, subtitle):
    fig, ax = figure("Weak-class recall", subtitle,
                     "Pooled weak-class recall = correctly detected dents, scratches and cracks / "
                     "all annotated instances of those three classes.")
    ts = [r["threshold"] for r in rows]
    x = np.arange(len(rows))
    for name, color in zip(CLASSES[:3], (BLUE, TEAL, RED)):
        ax.plot(x, [by_class[t, name]["recall"] for t in ts],
                marker="o", linewidth=2, color=color, label=name.capitalize())
    ax.plot(x, [r["weak_recall"] for r in rows], linestyle="--",
            marker="D", color=INK, label="Pooled weak classes", linewidth=1.8)
    ax.set_ylim(0, max(10, max(by_class[t, c]["recall"] for t in ts for c in CLASSES[:3]) * 1.25))
    ax.set_ylabel("Recall (%)")
    threshold_axis(ax, ts)
    ax.legend(loc="upper right", ncols=2, frameon=False)
    save(fig, output, "confidence_weak_class_recall.png")


def class_heatmap(rows, by_class, output, subtitle):
    fig, ax = figure("Class-wise recall across thresholds", subtitle,
                     "Values are fixed-threshold recall percentages. A zero means no correct matches "
                     "in that class, or no ground truth (zero convention).", size=(12, 6.3))
    fig.subplots_adjust(left=.18, right=.89, bottom=.19, top=.80)
    ts = [r["threshold"] for r in rows]
    values = np.array([[by_class[t, c]["recall"] for t in ts] for c in CLASSES])
    heat = ax.imshow(values, vmin=0, vmax=100, aspect="auto", cmap="Blues")
    ax.grid(False)
    for i in range(len(CLASSES)):
        for j in range(len(ts)):
            value = values[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    fontsize=9, color="white" if value > 55 else INK)
    threshold_axis(ax, ts)
    ax.set_yticks(range(len(CLASSES)), [c.capitalize() for c in CLASSES])
    fig.colorbar(heat, ax=ax, fraction=.044, pad=.035, label="Recall (%)")
    save(fig, output, "confidence_class_recall_heatmap.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN,
                        help="Directory containing Day 15 CSV and JSON reports")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    rows, by_class, settings = load_reports(run)
    best = max(rows, key=lambda r: (r["f1"], r["threshold"]))
    declared_best = settings["best_threshold_by_pooled_f1"]["threshold"]
    if float(declared_best) != best["threshold"]:
        raise ValueError("Best threshold in JSON does not match calculated pooled F1.")

    output = run / "charts"
    output.mkdir(parents=True, exist_ok=True)
    subtitle = (f"Validation: {settings['images_analyzed']} images | "
                f"{settings['ground_truth_annotations']} annotations | "
                f"Input {settings['image_size']} px | Match IoU {settings['match_iou']:.2f}")
    configure_style()
    overall_metrics(rows, output, subtitle, best)
    count_chart(rows, output, subtitle)
    tradeoff(rows, output, subtitle, best)
    weak_recall(rows, by_class, output, subtitle)
    class_heatmap(rows, by_class, output, subtitle)
    print("\n===== CONFIDENCE VISUALIZATION REPORT =====")
    print(f"Thresholds visualized: {len(rows)}")
    print(f"Damage categories: {len(CLASSES)}")
    print(f"Best tested pooled F1: {best['f1']:.2f}% at confidence {best['threshold']:.2f}")
    print(f"Best threshold weak-class recall: {best['weak_recall']:.2f}%")
    print(f"Charts generated: 5")
    print(f"Charts saved to: {output}")
    print("Confidence threshold visualization completed successfully!")


if __name__ == "__main__":
    main()
