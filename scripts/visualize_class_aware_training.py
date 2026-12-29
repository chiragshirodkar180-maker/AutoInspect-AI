"""Day 25: visualize the saved 2 x 2 class-aware training comparison.

Reads CSV and JSON reports only. Does not train or run model inference.
"""
import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "data/processed/evaluation/day25_class_aware_training"
CLASSES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
COUNTS = dict(zip(CLASSES, (501, 728, 177, 135, 141, 62)))
CASES = (("Day 20", 320), ("Day 20", 480), ("Day 25", 320), ("Day 25", 480))
CASE_LABELS = ("D20 / 320", "D20 / 480", "D25 / 320", "D25 / 480")
COLORS = ("#64748b", "#93a9c1", "#147d9b", "#1fb5a7")
INK, GRAY = "#18324c", "#5b6e80"
BASELINE_MATCH = True
OVERALL_METRICS = ("precision_percent", "recall_percent", "mAP50_percent",
                   "mAP50_95_percent", "weak_class_mean_AP50_95_percent")
CLASS_METRICS = ("precision_percent", "recall_percent", "AP50_percent", "AP50_95_percent")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def case(row):
    key = (row["model"], int(row["evaluation_resolution"]))
    if key not in CASES:
        raise ValueError(f"Unexpected evaluation case: {key}")
    expected_fraction = 0.20 if key[0] == "Day 20" else 1.0
    expected_epochs = 6
    expected_scale = 0.1
    if float(row["scale_augmentation"]) != expected_scale:
        raise ValueError(f"Incorrect scale augmentation for {key}")
    expected_profile = "cpu_pilot_480_20pct_6epochs_scale01" + ("_class_aware" if key[0] == "Day 25" else "")
    if row["profile"] != expected_profile:
        raise ValueError(f"Unexpected training profile for {key}")
    if int(row["training_epochs"]) != expected_epochs:
        raise ValueError(f"Incorrect training epoch count for {key}")
    if int(row["training_resolution"]) != 480:
        raise ValueError(f"Incorrect training resolution for {key}")
    if float(row["training_fraction"]) != expected_fraction:
        raise ValueError(f"Incorrect training fraction for {key}")
    if int(row["training_images"]) != 563 or abs(float(row["original_training_coverage_percent"]) - 100*563/2816) > .000001:
        raise ValueError(f"Incorrect original training image budget for {key}")
    if row["subset"] != ("sorted" if key[0] == "Day 20" else "class_aware"):
        raise ValueError(f"Incorrect subset for {key}")
    if int(row["training_annotations"]) != (1191 if key[0] == "Day 20" else 1242):
        raise ValueError(f"Incorrect annotation count for {key}")
    return key


def number(row, key, upper=None):
    value = float(row[key])
    if not math.isfinite(value) or value < 0 or (upper is not None and value > upper):
        raise ValueError(f"Invalid value for {key}: {value}")
    return value


def load_reports(run):
    meta = json.loads((run / "experiment_settings.json").read_text(encoding="utf-8"))
    if (meta["day"], meta["split"], int(meta["validation_images"]), int(meta["annotations"])) != (25, "val", 810, 1744):
        raise ValueError("Expected the full original validation split.")
    if meta["class_counts"] != COUNTS:
        raise ValueError("Unexpected metadata class counts.")
    expected_settings = dict(split="val", device="cpu", batch=2, workers=0,
                             conf=0.001, iou=0.70, max_det=300, rect=True, augment=False,
                             plots=False, save_json=False, verbose=False, exist_ok=False)
    if meta["settings"] != expected_settings or meta["evaluation_resolutions"] != [320,480]:
        raise ValueError("Unexpected validation settings or resolutions.")
    if set(meta["training_argument_differences"]) != {"data", "fraction", "name", "save_dir"}:
        raise ValueError("Unexpected training argument differences.")
    if meta["ultralytics_version"] != "8.4.251" or meta["pytorch_version"] != "2.16.0+cpu":
        raise ValueError("Unexpected evaluation software versions.")
    overall = {}
    for row in read_csv(run / "checkpoint_class_aware_comparison.csv"):
        key = case(row)
        if key in overall:
            raise ValueError(f"Duplicate overall result: {key}")
        if (int(row["validation_images"]), int(row["annotations"])) != (810, 1744):
            raise ValueError(f"Validation coverage mismatch: {key}")
        overall[key] = {k: number(row, k, 100) for k in OVERALL_METRICS}
        overall[key]["inference_ms"] = number(row, "inference_ms")
    if set(overall) != set(CASES):
        raise ValueError("Expected exactly four completed evaluations.")
    classes = {}
    for row in read_csv(run / "checkpoint_per_class_comparison.csv"):
        key = case(row)
        category = row["category"]
        if category not in COUNTS or int(row["class_id"]) != CLASSES.index(category):
            raise ValueError(f"Unexpected class mapping: {category}")
        if int(row["ground_truth"]) != COUNTS[category]:
            raise ValueError(f"Ground truth mismatch: {category}")
        if (key, category) in classes:
            raise ValueError(f"Duplicate class result: {key}, {category}")
        classes[key, category] = {k: number(row, k, 100) for k in CLASS_METRICS}
    if set(classes) != {(key, c) for key in CASES for c in CLASSES}:
        raise ValueError("Expected exactly 24 class-wise records.")
    for key in CASES:
        for overall_key, class_key, cats in (
            ("mAP50_percent", "AP50_percent", CLASSES),
            ("mAP50_95_percent", "AP50_95_percent", CLASSES),
            ("weak_class_mean_AP50_95_percent", "AP50_95_percent", CLASSES[:3])):
            mean = sum(classes[key, c][class_key] for c in cats) / len(cats)
            if abs(mean - overall[key][overall_key]) > .0002:
                raise ValueError(f"Overall and class AP mismatch: {key}, {overall_key}")
    best = max(CASES, key=lambda key: overall[key]["mAP50_95_percent"])
    declared = meta["best_by_validation_mAP50_95"]
    if case(declared) != best or abs(float(declared["mAP50_95_percent"]) -
                                    overall[best]["mAP50_95_percent"]) > .0002:
        raise ValueError("Best checkpoint metadata does not match the CSV.")
    # Check all 22 stored differences against the two source CSVs.
    effects = {}
    for size in (320, 480):
        a, b = ("Day 20", size), ("Day 25", size)
        for k in OVERALL_METRICS:
            effects[size, k] = (overall[a][k], overall[b][k])
        for c in CLASSES:
            effects[size, c + "_AP50_95"] = (classes[a,c]["AP50_95_percent"],
                                             classes[b,c]["AP50_95_percent"])
    seen = set()
    for row in read_csv(run / "class_aware_training_effect.csv"):
        key = (int(row["evaluation_resolution"]), row["metric"])
        if key in seen or key not in effects:
            raise ValueError(f"Unexpected training-effect record: {key}")
        seen.add(key)
        a, b = effects[key]
        actual = (float(row["day20_percent"]), float(row["day25_percent"]),
                  float(row["change_percentage_points"]))
        if any(not math.isfinite(v) for v in actual) or any(
                abs(x-y) > .0002 for x,y in zip(actual, (a,b,b-a))):
            raise ValueError(f"Training-effect mismatch: {key}")
    if seen != set(effects):
        raise ValueError("Incomplete training-effect report.")
    # Recompute the 58 historical-check rows against the actual fresh baseline.
    historical_rows = read_csv(run / "historical_baseline_check.csv")
    expected = {}
    for size in (320,480):
        base = ("Day 20", size)
        for metric in OVERALL_METRICS:
            expected["overall", size, "all", metric] = overall[base][metric]
        for c in CLASSES:
            for metric in CLASS_METRICS:
                expected["class", size, c, metric] = classes[base,c][metric]
    found = set()
    historical_deltas = []
    matches = []
    tol = .02
    if float(meta["historical_baseline_tolerance_pp"]) != tol:
        raise ValueError("Unexpected historical baseline tolerance.")
    for row in historical_rows:
        key = (row["scope"], int(row["evaluation_resolution"]), row["category"], row["metric"])
        if key in found or key not in expected:
            raise ValueError(f"Unexpected historical baseline row: {key}")
        found.add(key)
        historical = number(row, "historical_percent", 100)
        repeated = number(row, "repeated_percent", 100)
        delta = float(row["difference_percentage_points"])
        if not math.isfinite(delta) or abs(repeated - expected[key]) > .000001 or abs(delta - (repeated - historical)) > .000001:
            raise ValueError(f"Historical comparison row differs: {key}")
        match = abs(repeated - historical) <= tol + 1e-9
        if row["within_tolerance"].strip().lower() != str(match).lower():
            raise ValueError(f"Historical tolerance flag differs: {key}")
        matches.append(match)
        historical_deltas.append(abs(delta))
    if found != set(expected) or len(historical_rows) != 58:
        raise ValueError("Expected 58 historical baseline records.")
    matched = all(matches)
    max_delta = max(historical_deltas)
    if meta["historical_baseline_match"] is not matched or abs(float(meta["historical_baseline_max_absolute_difference_pp"]) - max_delta) > .000001:
        raise ValueError("Historical check metadata differs from CSV.")
    return overall, classes, effects, best, matched, max_delta


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "figure.facecolor": "white",
        "savefig.facecolor": "white"})


def figure(title, note, size=(12, 6.7), top=.79, bottom=.2, left=.10, right=.95):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    fig.suptitle("AutoInspect AI - " + title, x=.085, y=.96, ha="left",
                 fontsize=21, weight="bold")
    fig.text(.085, .89, "Day 25 | 810 validation images | 1,744 annotations | 563 training images per model",
             color=GRAY, fontsize=10.5)
    if not BASELINE_MATCH:
        note += "\nHistorical baseline differs; interpret cautiously."
    fig.text(.085, .04, note, color=GRAY, fontsize=10, wrap=True)
    ax.grid(axis="y", color="#e2e8f0", linewidth=.8)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, output, name):
    fig.savefig(output / name, dpi=180, bbox_inches="tight", pad_inches=.24)
    plt.close(fig)
    print(f"Saved: {name}")


def grouped(ax, series, labels, fmt=None, limits=None):
    x = np.arange(len(labels))
    width = .19
    for i, (values, label, color) in enumerate(series):
        bars = ax.bar(x+(i-(len(series)-1)/2)*width, values,
                      width=width*.94, color=color, label=label)
        if fmt:
            ax.bar_label(bars, fmt=fmt, padding=3, fontsize=8)
    ax.set_xticks(x, labels)
    if limits:
        ax.set_ylim(*limits)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.12),
              ncol=len(series), frameon=False, fontsize=10)


def plot_overall(overall, output):
    fig, ax = figure("Overall detection metrics",
        "Ultralytics validation metrics; precision and recall here are not fixed-confidence diagnostics.")
    keys = OVERALL_METRICS[:4]
    grouped(ax, [([overall[c][k] for k in keys], label, color)
                 for c,label,color in zip(CASES, CASE_LABELS, COLORS)],
            ["Precision","Recall","mAP50","mAP50-95"], "%.2f", (0,107))
    ax.set_ylabel("Metric (%)")
    save(fig, output, "overall_metric_comparison.png")


def plot_classes(classes, output):
    fig, ax = figure("Damage category AP50-95",
        "AP50-95 is average precision across IoU thresholds, not class accuracy. Weak classes are enlarged separately.")
    grouped(ax, [([classes[c,name]["AP50_95_percent"] for name in CLASSES], label, color)
                 for c,label,color in zip(CASES,CASE_LABELS,COLORS)],
            ["Dent","Scratch","Crack","Glass\nshatter","Lamp\nbroken","Tire\nflat"],
            None, (0,100))
    ax.set_ylabel("AP50-95 (%)")
    save(fig, output, "per_class_ap_comparison.png")


def plot_weak(overall, classes, output):
    fig, ax = figure("Weak-class detection",
        "Expanded scale for dent, scratch and crack. Weak-class mean AP is unweighted.")
    keys = CLASSES[:3]
    vals = [[classes[c,k]["AP50_95_percent"] for k in keys] +
            [overall[c]["weak_class_mean_AP50_95_percent"]] for c in CASES]
    maximum = max(max(v) for v in vals)
    grouped(ax, [(v,label,color) for v,label,color in zip(vals,CASE_LABELS,COLORS)],
            ["Dent","Scratch","Crack","Weak-class\nmean AP"], "%.3f",
            (0, max(.1, maximum*1.24)))
    ax.set_ylabel("AP50-95 (%)")
    save(fig, output, "weak_class_ap_comparison.png")


def plot_effect(effects, output):
    fig, ax = figure("Effect of class-aware dataset selection",
        "Day 25 minus Day 20 at the same evaluation size. All class AP values are AP50-95; changes are in percentage points (pp).",
        size=(11,8.5), left=.28, right=.88, bottom=.14)
    categories = ["Precision", "Recall", "mAP50", "mAP50-95", "Weak-class mean AP"] + [c.capitalize()+" AP" for c in CLASSES]
    metric_keys = list(OVERALL_METRICS) + [c+"_AP50_95" for c in CLASSES]
    matrix = np.array([[effects[size,k][1]-effects[size,k][0]
                        for size in (320,480)] for k in metric_keys])
    bound = max(.01, float(np.max(np.abs(matrix))))
    heat = ax.imshow(matrix, cmap="RdBu", aspect="auto",
                     norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound))
    ax.grid(False)
    ax.set_xticks([0,1],["320px evaluation","480px evaluation"])
    ax.set_yticks(np.arange(len(categories)), categories)
    for i in range(len(categories)):
        for j in range(2):
            v = matrix[i,j]
            ax.text(j,i,f"{v:+.4f}",ha="center",va="center",fontsize=12,
                    color="white" if abs(v)>bound*.60 else INK,weight="bold")
    fig.colorbar(heat, ax=ax, fraction=.05, pad=.05,label="Change (pp)")
    save(fig, output, "class_aware_training_effect.png")


def plot_inference(overall, output):
    fig, ax = figure("Inference speed comparison",
        "CPU forward-pass time per image reported by Ultralytics; excludes preprocessing and postprocessing.")
    vals = [overall[c]["inference_ms"] for c in CASES]
    bars = ax.bar(np.arange(4), vals, width=.54, color=COLORS)
    ax.bar_label(bars, fmt="%.2f ms", padding=4, fontsize=11)
    ax.set_xticks(np.arange(4),["Day 20\nEval 320","Day 20\nEval 480",
                               "Day 25\nEval 320","Day 25\nEval 480"])
    ax.set_ylabel("Inference time (ms/image; lower is better)")
    ax.set_ylim(0,max(1,max(vals)*1.20))
    save(fig, output, "inference_time_comparison.png")


TRAINING = ROOT / "data/processed/training"
TRAINING_RUNS = (
    ("Day 20", "cpu_pilot_480_20pct_6epochs_scale01", 6),
    ("Day 25", "cpu_pilot_480_20pct_6epochs_scale01_class_aware", 6),
)
EPOCH_METRICS = ("metrics/precision(B)", "metrics/recall(B)",
                 "metrics/mAP50(B)", "metrics/mAP50-95(B)")
LOSS_TYPES = ("box", "cls", "dfl")


def load_training_curves(training):
    curves = {}
    keys = ("time",) + EPOCH_METRICS + tuple(
        f"{split}/{loss}_loss" for split in ("train", "val") for loss in LOSS_TYPES)
    for day, profile, epochs in TRAINING_RUNS:
        path = training / profile / "results.csv"
        rows = [{k.strip(): v for k, v in row.items()} for row in read_csv(path)]
        if len(rows) != epochs or [int(row["epoch"]) for row in rows] != list(range(1, epochs+1)):
            raise ValueError(f"Expected exactly {epochs} sequential epochs in {path}")
        vals = {key: [number(row, key, 1 if key in EPOCH_METRICS else None)
                      for row in rows] for key in keys}
        if any(b < a for a, b in zip(vals["time"], vals["time"][1:])):
            raise ValueError(f"Expected cumulative epoch times in {path}")
        curves[day] = dict(epochs=list(range(1, epochs+1)), **vals)
    return curves


def curve_figure(title, note, rows, cols, size, top, bottom, hspace):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False)
    fig.subplots_adjust(left=.085, right=.96, bottom=bottom, top=top,
                        hspace=hspace, wspace=.29)
    fig.suptitle("AutoInspect AI - " + title, x=.085, y=.97, ha="left",
                 fontsize=21, weight="bold")
    fig.text(.085, .91, "Day 25 | 563 training images per model (19.99%) | 480px training | 6 epochs | Scale: 0.1",
             color=GRAY, fontsize=10.5)
    if not BASELINE_MATCH:
        note += "\nHistorical baseline differs; interpret cautiously."
    fig.text(.085, .035, note, color=GRAY, fontsize=10, wrap=True)
    for ax in axes.flat:
        ax.grid(axis="y", color="#e2e8f0", linewidth=.8)
        ax.set_axisbelow(True)
        ax.set_xticks(range(1,7))
        ax.set_xlim(.8,6.2)
        ax.set_xlabel("Epoch")
    return fig, axes


def plot_epoch_metrics(curves, output):
    fig, axes = curve_figure("Epoch-wise validation performance",
        "Values are from training results.csv, not the separate checkpoint evaluations. Both checkpoints were trained separately for six epochs.",
        2, 2, (12, 8), .80, .12, .52)
    labels = ("Precision", "Recall", "mAP50", "mAP50-95")
    for ax, key, label in zip(axes.flat, EPOCH_METRICS, labels):
        for day, color in (("Day 20", COLORS[0]), ("Day 25", COLORS[2])):
            c = curves[day]
            ax.plot(c["epochs"], [v*100 for v in c[key]], label=day,
                    marker="o", linewidth=2, color=color)
        ax.set_title(label, color=INK)
        ax.set_ylabel("Metric (%)")
        ax.set_ylim(0,100)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5,.87),
               ncol=2, frameon=False)
    save(fig, output, "epoch_metric_comparison.png")


def plot_losses(curves, output):
    fig, axes = curve_figure("Training and validation loss",
        "Declining validation loss can indicate learning; six epochs alone cannot establish absence of overfitting. Compare each loss separately.",
        2, 3, (14,8), .80, .12, .55)
    for col, (loss, name) in enumerate(zip(LOSS_TYPES, ("Box loss", "Classification loss", "Distribution focal loss"))):
        ymax = max(v for c in curves.values() for split in ("train","val")
                   for v in c[f"{split}/{loss}_loss"])
        for row, split in enumerate(("train","val")):
            ax = axes[row,col]
            for day,color in (("Day 20", COLORS[0]), ("Day 25", COLORS[2])):
                c=curves[day]
                ax.plot(c["epochs"], c[f"{split}/{loss}_loss"], label=day,
                        color=color, marker="o", linewidth=2)
            ax.set_title(f"{split.capitalize()} - {name}", fontsize=12, color=INK)
            ax.set_ylabel("Loss")
            ax.set_ylim(0, max(.1,ymax*1.10))
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5,.87),
               ncol=2, frameon=False)
    save(fig, output, "training_validation_loss.png")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=None,
                        help="Directory containing the completed four-run reports")
    parser.add_argument("--training-dir", type=Path, default=TRAINING,
                        help="Folder containing both original training run directories")
    parser.add_argument("--dry-run", action="store_true", help="Validate existing reports without creating charts.")
    args=parser.parse_args()
    global BASELINE_MATCH
    if args.run_dir is not None:
        run=args.run_dir.resolve()
    else:
        # Completed reports contain the final experiment metadata. Ignore incomplete runs.
        candidates = [p for p in DEFAULT_RUN.parent.glob(DEFAULT_RUN.name+"*")
                      if p.is_dir() and (p/"experiment_settings.json").is_file()
                      and (p.name == DEFAULT_RUN.name or p.name.startswith(DEFAULT_RUN.name+"_"))]
        if not candidates:
            raise FileNotFoundError(f"No completed comparison found in {DEFAULT_RUN.parent}")
        run=max(candidates, key=lambda p: ((p/"experiment_settings.json").stat().st_mtime_ns,p.name)).resolve()
    print("===== AUTOINSPECT AI - DAY 25 VISUALIZATION =====")
    print(f"Comparison report: {run}")
    overall,classes,effects,best,BASELINE_MATCH,max_delta=load_reports(run)
    curves=load_training_curves(args.training_dir.resolve())
    print("Verified: 4 overall, 24 class, 22 effect, 58 historical check and 12 epoch rows.")
    print(f"Historical Day 20 baseline check: {'match' if BASELINE_MATCH else 'DIFFERENCES FOUND'} (max delta {max_delta:.6f} pp)")
    if not BASELINE_MATCH:
        print("WARNING: Historical reproduction differs. Investigate before interpreting results.")
    print("\n===== CONTROLLED CHECKPOINT METRICS =====")
    for key in CASES:
        v=overall[key]
        print(f"{key[0]} / {key[1]}px | P {v['precision_percent']:.2f}% | R {v['recall_percent']:.2f}% | mAP50 {v['mAP50_percent']:.2f}% | mAP50-95 {v['mAP50_95_percent']:.2f}% | Weak AP {v['weak_class_mean_AP50_95_percent']:.4f}% | {v['inference_ms']:.2f} ms/image")
    print("\n===== SAME-RESOLUTION AP CHANGES (DAY 25 MINUS DAY 20) =====")
    for size in (320,480):
        for metric in ("mAP50_95_percent", "weak_class_mean_AP50_95_percent", *(c + "_AP50_95" for c in CLASSES)):
            a,b=effects[size,metric]
            print(f"{size}px | {metric}: {a:.4f}% -> {b:.4f}% ({b-a:+.4f} pp)")
    if args.dry_run:
        print("Dry run completed successfully! No charts created.")
        return
    output=run/"charts"
    if output.exists() and any(output.iterdir()):
        output=run/("charts_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True,exist_ok=True)
    style()
    plot_overall(overall,output)
    plot_classes(classes,output)
    plot_weak(overall,classes,output)
    plot_effect(effects,output)
    plot_inference(overall,output)
    plot_epoch_metrics(curves,output)
    plot_losses(curves,output)
    weak_best=max(CASES,key=lambda c: overall[c]["weak_class_mean_AP50_95_percent"])
    print("\n===== DAY 25 VISUALIZATION REPORT =====")
    print("Experiments visualized: 4")
    print("Damage categories: 6")
    print(f"Best overall mAP50-95: {best[0]} at {best[1]}px "
          f"({overall[best]['mAP50_95_percent']:.2f}%)")
    print(f"Best weak-class mean AP50-95: {weak_best[0]} at {weak_best[1]}px "
          f"({overall[weak_best]['weak_class_mean_AP50_95_percent']:.4f}%)")
    fastest=min(CASES,key=lambda c: overall[c]["inference_ms"])
    print(f"Fastest measured CPU inference: {fastest[0]} at {fastest[1]}px "
          f"({overall[fastest]['inference_ms']:.2f} ms/image)")
    for day, c in curves.items():
        print(f"{day} final epoch mAP50-95: {c[EPOCH_METRICS[3]][-1]*100:.4f}%")
        print(f"{day} validation loss (first -> last epoch):")
        for loss in LOSS_TYPES:
            v = c[f"val/{loss}_loss"]
            print(f"  {loss}: {v[0]:.5f} -> {v[-1]:.5f}")
    print("Interpretation: validation comparison only; one seed per subset and equal image budget, but different image and annotation composition.")
    print("Charts generated: 7")
    print(f"Charts saved to: {output}")
    print("Day 25 class-aware training visualization completed successfully!")


if __name__=="__main__":
    main()
