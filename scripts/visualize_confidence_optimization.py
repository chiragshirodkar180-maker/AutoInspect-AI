"""Day 21: visualize saved fixed-confidence diagnostics. No model inference.

Reads the complete Day 21 CSV/JSON reports, verifies their arithmetic and
coverage, and generates eight charts. This is not an AP/mAP evaluation.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/processed/evaluation/day21_confidence_optimization"
CASES = (("Day 18", 320), ("Day 18", 480), ("Day 20", 320), ("Day 20", 480))
LABELS = ("D18 / 320", "D18 / 480", "D20 / 320", "D20 / 480")
COLORS = ("#64748b", "#93a9c1", "#147d9b", "#19b1a3")
INK, GRAY = "#18324c", "#5b6e80"
CLASSES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
COUNTS = (501, 728, 177, 135, 141, 62)
THRESHOLDS = (.01, .05, .10, .15, .20, .25, .35, .50, .65, .75, .85, .90)
FIXED = .25
ERRORS = ("classification_error", "localization_error",
          "classification_and_localization_error", "extra_overlapping_prediction",
          "unmatched_prediction", "missed_ground_truth")
COUNT_KEYS = ("ground_truth", "predictions", "true_positives", "false_positives", "false_negatives")
METRICS = ("precision_percent", "recall_percent", "f1_percent", "weak_class_recall_percent")
METRIC_LABELS = ("Pooled precision", "Pooled recall", "Pooled F1", "Weak-class recall")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def key(row):
    k = (row["model"], int(row["evaluation_resolution"]), float(row["threshold"]))
    verify(k[:2] in CASES and k[2] in THRESHOLDS, f"Unexpected case/threshold: {k}")
    return k


def pct(n, d):
    return 100 * n / d if d else 0.0


def check_pct(value, expected):
    verify(math.isfinite(value) and abs(value - expected) <= .00011,
           f"Percentage mismatch: {value} vs {expected}")


def parse_score(row):
    result = {k: int(row[k]) for k in COUNT_KEYS}
    verify(min(result.values()) >= 0, "Negative detection count.")
    gt, pred, tp, fp, fn = (result[k] for k in COUNT_KEYS)
    verify(gt == tp + fn and pred == tp + fp, "Detection counts do not reconcile.")
    for k, expected in zip(METRICS[:3], (pct(tp, pred), pct(tp, gt), pct(2*tp, 2*tp+fp+fn))):
        result[k] = float(row[k])
        check_pct(result[k], expected)
    return result


def parse_overall(row):
    r = parse_score(row)
    weak_gt = int(row["weak_class_ground_truth"])
    weak_tp = int(row["weak_class_true_positives"])
    verify(r["ground_truth"] == sum(COUNTS) and weak_gt == sum(COUNTS[:3])
           and 0 <= weak_tp <= min(weak_gt, r["true_positives"]), "Unexpected validation counts.")
    r.update(weak_class_ground_truth=weak_gt, weak_class_true_positives=weak_tp,
             weak_class_recall_percent=float(row["weak_class_recall_percent"]))
    check_pct(r["weak_class_recall_percent"], pct(weak_tp, weak_gt))
    return r


def rank(k, overall):
    r = overall[k]
    tp, fp, fn = (r[x] for x in COUNT_KEYS[2:])
    return (pct(2*tp, 2*tp+fp+fn), k[2])


def load_reports(run):
    meta = json.loads((run / "experiment_settings.json").read_text(encoding="utf-8-sig"))
    required = {"dataset_split": "validation", "smoke_test": False,
                "fixed_comparison_threshold": FIXED, "inference_confidence": .01,
                "match_iou": .50, "lower_iou": .10, "nms_iou": .70,
                "max_det": 300, "device": "cpu",
                "training_scale": {"Day 18": 0.5, "Day 20": 0.1}}
    verify(all(meta.get(k) == v for k, v in required.items()), "Incorrect experiment settings.")
    verify(tuple(meta["thresholds"]) == THRESHOLDS, "Unexpected thresholds.")
    case_metadata = meta["cases"]
    verify(len(case_metadata) == 4 and
           {(r["model"], int(r["evaluation_resolution"])) for r in case_metadata} == set(CASES)
           and all(r["images_analyzed"] == 810 and r["ground_truth_annotations"] == 1744
                   for r in case_metadata), "Expected four full validation evaluations.")

    all_keys = {(*c, t) for c in CASES for t in THRESHOLDS}
    overall, classes, events = {}, {}, {}
    for row in csv_rows(run / "checkpoint_threshold_comparison.csv"):
        k = key(row)
        verify(k not in overall, f"Duplicate overall record: {k}")
        overall[k] = parse_overall(row)
    verify(set(overall) == all_keys, "Expected exactly 48 overall records.")
    for row in csv_rows(run / "per_class_threshold_comparison.csv"):
        k = key(row)
        cls = int(row["class_id"])
        verify(0 <= cls < 6 and row["class"] == CLASSES[cls], "Class mapping mismatch.")
        verify((*k, cls) not in classes, "Duplicate class record.")
        r = parse_score(row)
        verify(r["ground_truth"] == COUNTS[cls], "Class ground-truth count mismatch.")
        classes[*k, cls] = r
    verify(set(classes) == {(*k, cls) for k in all_keys for cls in range(6)},
           "Expected exactly 288 class records.")
    for k, r in overall.items():
        for field in COUNT_KEYS:
            verify(sum(classes[*k, cls][field] for cls in range(6)) == r[field],
                   f"Class totals do not reconcile: {k}, {field}")
        verify(sum(classes[*k, cls]["true_positives"] for cls in range(3)) ==
               r["weak_class_true_positives"], f"Weak-class TP mismatch: {k}")

    for row in csv_rows(run / "error_type_comparison.csv"):
        k = key(row)
        kind = row["error_type"]
        verify(kind in ("true_positive", *ERRORS) and (*k, kind) not in events,
               "Unexpected or duplicate error-type record.")
        count = int(row["count"])
        verify(count >= 0, "Negative event count.")
        events[*k, kind] = count
    verify(set(events) == {(*k, e) for k in all_keys for e in ("true_positive", *ERRORS)},
           "Expected exactly 336 event records.")
    for k, r in overall.items():
        paired = sum(events[*k, e] for e in ERRORS[:3])
        verify(events[*k, "true_positive"] == r["true_positives"] and
               paired + events[*k, ERRORS[3]] + events[*k, ERRORS[4]] == r["false_positives"]
               and paired + events[*k, ERRORS[5]] == r["false_negatives"],
               f"Error events do not reconcile: {k}")

    fixed, best = {}, {}
    for filename, target in (("fixed_threshold_comparison.csv", fixed),
                             ("best_operating_points.csv", best)):
        for row in csv_rows(run / filename):
            k = key(row)
            verify(k[:2] not in target and parse_overall(row) == overall[k],
                   f"Duplicate or mismatched summary: {filename}")
            target[k[:2]] = k
        verify(set(target) == set(CASES), f"Incomplete summary: {filename}")
    for c in CASES:
        verify(fixed[c][2] == FIXED, "Wrong fixed threshold.")
        verify(best[c] == max(((*c,t) for t in THRESHOLDS), key=lambda k: rank(k, overall)),
               f"Incorrect best operating point: {c}")

    effect_keys = set()
    for row in csv_rows(run / "fixed_threshold_effect.csv"):
        size, metric = int(row["evaluation_resolution"]), row["metric"]
        verify(size in (320,480) and metric in METRICS and float(row["threshold"]) == FIXED
               and (size,metric) not in effect_keys, "Unexpected fixed-threshold effect record.")
        effect_keys.add((size,metric))
        a = overall["Day 18",size,FIXED][metric]
        b = overall["Day 20",size,FIXED][metric]
        values = tuple(float(row[k]) for k in ("day18_percent","day20_percent","change_percentage_points"))
        verify(all(math.isfinite(x) and abs(x-y) <= .00011 for x,y in zip(values,(a,b,b-a))),
               "Fixed-threshold effect mismatch.")
    verify(effect_keys == {(s,m) for s in (320,480) for m in METRICS},
           "Incomplete fixed-threshold effect report.")
    return overall, classes, events, best, meta


def setup():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
        "text.color":INK, "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
        "axes.spines.top":False, "axes.spines.right":False, "axes.titleweight":"bold",
        "figure.facecolor":"white", "savefig.facecolor":"white"})


def header(fig, title, note, top=.77):
    fig.suptitle("AutoInspect AI - " + title, x=.07, y=.96, ha="left",
                 weight="bold", fontsize=21)
    fig.text(.07,.895,"Day 21 | 810 validation images | 1,744 annotations | Match IoU 0.50",
             color=GRAY, fontsize=10.5)
    fig.text(.07,.045,note,color=GRAY,fontsize=9.5,wrap=True)
    fig.subplots_adjust(left=.10,right=.96,top=top,bottom=.17)


def grid_axis(ax, axis="y"):
    ax.grid(axis=axis,color="#e2e8f0",linewidth=.8)
    ax.set_axisbelow(True)


def save(fig, output, filename):
    fig.savefig(output / filename,dpi=180,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)
    print(f"Saved: {filename}")


def grouped(ax, rows, labels, format_string, ylabel):
    x = np.arange(len(labels))
    width = .19
    for i,c in enumerate(CASES):
        bars = ax.bar(x+(i-1.5)*width,rows[c],width*.93,color=COLORS[i],label=LABELS[i])
        ax.bar_label(bars,fmt=format_string,padding=3,fontsize=8)
    ax.set_xticks(x,labels)
    ax.set_ylabel(ylabel)
    grid_axis(ax)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.13),ncol=4,frameon=False,fontsize=10)


def plot_thresholds(overall, best, output):
    fig, axs = plt.subplots(2,2,figsize=(13,8.8))
    header(fig,"Confidence threshold metrics",
        "Thresholds are discrete settings. Pooled fixed-threshold metrics use retained post-NMS boxes; not mAP.",
        top=.79)
    fig.subplots_adjust(hspace=.39,wspace=.24,bottom=.13)
    x = np.arange(len(THRESHOLDS))
    for ax,metric,label in zip(axs.flat,METRICS,METRIC_LABELS):
        for i,c in enumerate(CASES):
            y = [overall[*c,t][metric] for t in THRESHOLDS]
            ax.plot(x,y,color=COLORS[i],marker="o",markersize=4,linewidth=2,label=LABELS[i])
            if metric == "f1_percent":
                t = best[c][2]
                ax.scatter(THRESHOLDS.index(t),overall[best[c]][metric],s=105,
                           facecolor="white",edgecolor=COLORS[i],linewidth=2,zorder=5)
        ax.set_title(label,fontsize=13)
        ax.set_xticks(x,[f"{t:.2f}" for t in THRESHOLDS],rotation=45,fontsize=8)
        ax.set_ylabel("%")
        ax.set_ylim(bottom=0)
        grid_axis(ax)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="upper center",
               bbox_to_anchor=(.52,.856),ncol=4,frameon=False)
    save(fig,output,"confidence_threshold_metrics.png")


def plot_pr(overall,best,output):
    fig,axs=plt.subplots(1,2,figsize=(12.8,6.6),sharex=True,sharey=True)
    header(fig,"Precision-recall operating points",
           "Markers represent tested confidence settings; the rings mark each maximum tested pooled F1. This is not an AP curve.",
           top=.77)
    fig.subplots_adjust(wspace=.15)
    for j,size in enumerate((320,480)):
        ax=axs[j]
        for i,c in enumerate(CASES):
            if c[1]!=size:continue
            xs=[overall[*c,t]["recall_percent"] for t in THRESHOLDS]
            ys=[overall[*c,t]["precision_percent"] for t in THRESHOLDS]
            ax.plot(xs,ys,color=COLORS[i],marker="o",markersize=5,linestyle=":",
                    linewidth=1.8,label=f"{LABELS[i]} | best conf {best[c][2]:.2f}")
            r=overall[best[c]]
            ax.scatter(r["recall_percent"],r["precision_percent"],s=150,
                       facecolor="white",edgecolor=COLORS[i],linewidth=2.4,zorder=5)
        ax.set_title(f"{size}px evaluation")
        ax.set_xlim(0,min(100,max(10,max(r["recall_percent"] for r in overall.values())*1.15))); ax.set_ylim(0,100)
        ax.set_xlabel("Pooled recall (%)")
        grid_axis(ax,"both")
        ax.legend(frameon=False,loc="best",fontsize=9)
    axs[0].set_ylabel("Pooled precision (%)")
    save(fig,output,"precision_recall_operating_points.png")


def plot_fixed_metrics(overall,output):
    fig,ax=plt.subplots(figsize=(12.4,6.7))
    header(fig,"Fixed-confidence metrics",
           "Confidence 0.25. Weak recall pools correctly matched dent, scratch and crack annotations.")
    grouped(ax,{c:[overall[*c,FIXED][m] for m in METRICS] for c in CASES},
            ["Precision","Recall","F1","Weak-class\nrecall"],"%.2f","Percentage (%)")
    ax.set_ylim(0,min(110,max(20, max(overall[*c,FIXED][m] for c in CASES for m in METRICS)*1.22)))
    save(fig,output,"fixed_threshold_metrics.png")


def plot_counts(overall,output):
    fig,ax=plt.subplots(figsize=(12,6.7))
    header(fig,"Fixed-confidence detection counts",
           "Confidence 0.25 | Ground truth = TP + FN; predictions = TP + FP.")
    values={c:[overall[*c,FIXED][m] for m in ("true_positives","false_positives","false_negatives")]
            for c in CASES}
    grouped(ax,values,["True positives","False positives","False negatives"],"%d","Detection count")
    ax.set_ylim(0,max(1,max(max(v) for v in values.values()))*1.18)
    save(fig,output,"fixed_threshold_detection_counts.png")


def plot_class_recall(classes,output):
    fig,ax=plt.subplots(figsize=(11.4,7))
    header(fig,"Fixed-confidence class recall",
           "Confidence 0.25 | Recall is matched ground truths divided by the class annotation count.",
           top=.78)
    matrix=np.array([[classes[*c,FIXED,cls]["recall_percent"] for c in CASES]
                       for cls in range(6)])
    im=ax.imshow(matrix,cmap="Blues",vmin=0,vmax=100,aspect="auto")
    ax.set_xticks(range(4),LABELS)
    ax.set_yticks(range(6),[f"{c.title()} ({n})" for c,n in zip(CLASSES,COUNTS)])
    ax.tick_params(length=0)
    for i in range(6):
        for j in range(4):
            v=matrix[i,j]
            ax.text(j,i,f"{v:.2f}%",ha="center",va="center",weight="bold",
                    color="white" if v>55 else INK,fontsize=13)
    bar=fig.colorbar(im,ax=ax,pad=.03)
    bar.set_label("Recall (%)")
    fig.subplots_adjust(left=.24,right=.93,bottom=.14)
    save(fig,output,"fixed_threshold_class_recall.png")


def plot_errors(events,output):
    fig,ax=plt.subplots(figsize=(13,7.5))
    header(fig,"Fixed-confidence error distribution",
           "Confidence 0.25 | Paired classification/localization errors contribute both one FP and one FN.")
    y=np.arange(len(ERRORS)); height=.18
    for i,c in enumerate(CASES):
        values=[events[*c,FIXED,e] for e in ERRORS]
        bars=ax.barh(y+(i-1.5)*height,values,height*.93,color=COLORS[i],label=LABELS[i])
        ax.bar_label(bars,fmt="%d",padding=3,fontsize=8)
    ax.set_yticks(y,["Classification","Localization","Classification +\nlocalization",
                    "Extra overlapping\nprediction","Unmatched prediction","Missed ground truth"])
    ax.invert_yaxis()
    ax.set_xlabel("Diagnostic event count")
    max_value=max(events[*c,FIXED,e] for c in CASES for e in ERRORS)
    ax.set_xlim(0,max(1,max_value)*1.18)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.12),ncol=4,frameon=False)
    grid_axis(ax,"x")
    fig.subplots_adjust(left=.23)
    save(fig,output,"fixed_threshold_error_distribution.png")


def plot_best(overall,best,output):
    fig,ax=plt.subplots(figsize=(12,6.6))
    header(fig,"Best tested confidence operating points",
           "Each threshold maximizes pooled F1 among the 12 tested settings on validation only; not a deployment guarantee.")
    x=np.arange(4); width=.32
    f=[overall[best[c]]["f1_percent"] for c in CASES]
    w=[overall[best[c]]["weak_class_recall_percent"] for c in CASES]
    a=ax.bar(x-width/2,f,width,color="#147d9b",label="Pooled F1")
    b=ax.bar(x+width/2,w,width,color="#19b1a3",label="Weak-class recall")
    for bars in (a,b):ax.bar_label(bars,fmt="%.2f",padding=4,fontsize=10)
    ax.set_xticks(x,[f"{label}\nConf {best[c][2]:.2f}" for label,c in zip(LABELS,CASES)])
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0,max(10,max(f+w)*1.25))
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.12),ncol=2,frameon=False)
    grid_axis(ax)
    save(fig,output,"best_operating_points.png")


def plot_effect(overall, output):
    fig, ax = plt.subplots(figsize=(11.5, 6.7))
    header(fig, "Effect of reduced scale at fixed confidence",
           "Day 20 minus Day 18 at confidence 0.25 and the same evaluation size. Positive changes are improvements.",
           top=.78)
    matrix = np.array([[overall["Day 20", size, FIXED][m] -
                        overall["Day 18", size, FIXED][m]
                        for size in (320, 480)] for m in METRICS])
    vmax = max(1, float(np.abs(matrix).max()))
    im = ax.imshow(matrix, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(2), ["320px evaluation", "480px evaluation"])
    ax.set_yticks(range(4), METRIC_LABELS)
    ax.tick_params(length=0)
    for i in range(4):
        for j in range(2):
            v = matrix[i,j]
            ax.text(j,i,f"{v:+.2f}",ha="center",va="center",weight="bold",
                    color="white" if abs(v) > vmax*.65 else INK, fontsize=15)
    fig.colorbar(im, ax=ax, pad=.03).set_label("Change (percentage points)")
    fig.subplots_adjust(left=.25,right=.93,bottom=.16)
    save(fig,output,"fixed_threshold_effect.png")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=RUN,help="Full Day 21 evaluation directory.")
    args=parser.parse_args()
    overall,classes,events,best,meta=load_reports(args.run_dir)
    print("Validated 48 overall, 288 per-class and 336 error-type records.")
    print("Historical Day 19 baseline check:",meta["historical_baseline_check"]["status"])
    output=args.run_dir/"charts"
    output.mkdir(exist_ok=True)
    setup()
    plot_thresholds(overall,best,output)
    plot_pr(overall,best,output)
    plot_fixed_metrics(overall,output)
    plot_counts(overall,output)
    plot_class_recall(classes,output)
    plot_errors(events,output)
    plot_best(overall,best,output)
    plot_effect(overall,output)
    print(f"Charts saved to: {output}")
    print("Day 21 confidence optimization visualization completed successfully!")


if __name__=="__main__":
    main()
