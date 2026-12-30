"""Day 26: visualize the controlled Day 20/25 fixed-confidence comparison. No inference.

Reads Day 26 CSV/JSON reports, verifies arithmetic, detail identities,
size/paired summaries and historical checks, and generates twelve charts. This is not an AP/mAP evaluation.
"""
import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/processed/evaluation/day26_class_aware_confidence"
CASES = (("Day 20", 320), ("Day 20", 480), ("Day 25", 320), ("Day 25", 480))
LABELS = ("D20 / 320", "D20 / 480", "D25 / 320", "D25 / 480")
COLORS = ("#64748b", "#93a9c1", "#147d9b", "#19b1a3")
INK, GRAY = "#18324c", "#5b6e80"
CLASSES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
COUNTS = (501, 728, 177, 135, 141, 62)
THRESHOLDS = (.01, .05, .10, .15, .20, .25, .35, .50, .65, .75, .85, .90)
FIXED = .25
DETAIL = (.01, .05, .10, .20, .25)
STATES = ("both_matched", "day20_only", "day25_only", "neither_matched")
GT_EVENTS = ("true_positive", "classification_error", "localization_error",
             "classification_and_localization_error", "missed_ground_truth")
GROUPS = [(name, (i,)) for i,name in enumerate(CLASSES)] + [("weak classes", (0,1,2)), ("all classes", tuple(range(6)))]
BINS = (("overall","all"), ("small","area >= 1024"), ("small","area < 1024"),
        ("thin","short side >= 16"), ("thin","short side < 16"))
BASELINE_LABEL = ""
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
    den = 2*tp+fp+fn
    return (2*tp/den if den else 0.0, k[2])


def load_reports(run):
    meta = json.loads((run / "experiment_settings.json").read_text(encoding="utf-8-sig"))
    required = {"dataset_split": "validation", "smoke_test": False,
                "fixed_comparison_threshold": FIXED, "inference_confidence": .01,
                "match_iou": .50, "lower_iou": .10, "nms_iou": .70,
                "max_det": 300, "device": "cpu",
                "day": 26, "geometry_projection": 480, "small_area_threshold": 1024,
                "thin_short_side_threshold": 16}
    verify(all(meta.get(k) == v for k, v in required.items()), "Incorrect experiment settings.")
    verify(tuple(meta["thresholds"]) == THRESHOLDS and tuple(meta["detail_thresholds"]) == DETAIL,
           "Unexpected threshold settings.")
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
        a = overall["Day 20",size,FIXED][metric]
        b = overall["Day 25",size,FIXED][metric]
        values = tuple(float(row[k]) for k in ("day20_percent","day25_percent","change_percentage_points"))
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
    fig.text(.07,.895,"Day 26 | 810 validation images | 1,744 annotations | Match IoU 0.50",
             color=GRAY, fontsize=10.5)
    if BASELINE_LABEL:
        fig.text(.96,.895,BASELINE_LABEL,ha="right",fontsize=9,color="#b45309")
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
    header(fig, "Class-aware training effect at fixed confidence",
           "Day 25 minus Day 20 at confidence 0.25 and the same evaluation size. Pooled diagnostic percentages, not AP.",
           top=.78)
    matrix = np.array([[overall["Day 25", size, FIXED][m] -
                        overall["Day 20", size, FIXED][m]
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


def count_field(row, field):
    n=int(row[field])
    verify(n>=0,f"Negative count: {field}")
    return n


def verify_detail_reports(run, overall, classes, events, meta):
    """Rebuild all annotation-level summaries independently from CSV data."""
    detail_keys={(*c,t) for c in CASES for t in DETAIL}
    details={}
    identities={}
    stats=Counter()
    grouped_details={}
    for row in csv_rows(run/"ground_truth_details.csv"):
        k=key(row)
        verify(k in detail_keys,"Unexpected detailed threshold")
        c=int(row["class_id"])
        verify(0<=c<6 and row["class"]==CLASSES[c],"Detailed class identity mismatch")
        image=row["image"]
        idx=count_field(row,"gt_index")
        verify(bool(image),"Empty image name")
        gt=(image,idx)
        dk=(*k,*gt)
        verify(dk not in details,"Duplicate per-annotation row")
        area,short=float(row["projected_area"]),float(row["projected_short_side"])
        w,h=int(row["image_width"]),int(row["image_height"])
        small,thin=int(row["small"]),int(row["thin"])
        verify(w>0 and h>0 and math.isfinite(area) and math.isfinite(short) and area>0 and short>0
               and small==int(area<1024) and thin==int(short<16),"Invalid projected geometry")
        identity=(c,w,h,area,short,small,thin)
        verify(gt not in identities or identities[gt]==identity,"GT identity/geometry changed across cases")
        identities[gt]=identity
        event=row["event"]
        verify(event in GT_EVENTS,"Unexpected ground-truth event")
        if row["example_image"]:
            verify(c==2 and k[2]==FIXED,"Unexpected example association")
            image_path=(run/row["example_image"]).resolve()
            verify(image_path.is_relative_to(run.resolve()) and image_path.is_file(),"Missing crack example")
        r=dict(c=c,area=area,short=short,small=small,thin=thin,event=event,example=row["example_image"])
        details[dk]=r
        grouped_details.setdefault(k,[]).append(r)
        stats[(*k,c,event)]+=1
    verify(len(details)==34880 and len(identities)==1744,"Expected 34,880 details for 1,744 GT identities")
    verify(set(grouped_details)==detail_keys,"Detailed report is incomplete")
    verify(tuple(sum(v[0]==c for v in identities.values()) for c in range(6))==COUNTS,
           "Detailed class identity totals differ")
    for k in detail_keys:
        verify(len(grouped_details[k])==1744,"Detailed case size differs")
        for c in range(6):
            verify(sum(stats[(*k,c,e)] for e in GT_EVENTS)==COUNTS[c]
                   and stats[(*k,c,"true_positive")]==classes[(*k,c)]["true_positives"],
                   "Detailed class totals differ")
        for e in GT_EVENTS:
            verify(sum(stats[(*k,c,e)] for c in range(6))==events[(*k,e)],
                   "Detailed event totals differ")

    # Reconcile size summaries including count and event totals; never convert
    # undefined recalls for empty groups to zero.
    expected_sizes={}
    for k,records in grouped_details.items():
        for name,ids in GROUPS:
            group=[r for r in records if r["c"] in ids]
            for strat,bucket in BINS:
                subset=group if strat=="overall" else [r for r in group
                    if r[strat]==int("<" in bucket)]
                hist=Counter(r["event"] for r in subset)
                n,tp=len(subset),hist["true_positive"]
                expected_sizes[(*k,name,strat,bucket)]=(n,tp,hist)
    sizes={}
    for row in csv_rows(run/"size_stratified_recall.csv"):
        k=(*key(row),row["class_group"],row["stratification"],row["bucket"])
        verify(k in expected_sizes and k not in sizes,"Duplicate or unknown size-summary row")
        n,tp,hist=expected_sizes[k]
        verify(count_field(row,"ground_truth")==n and count_field(row,"true_positives")==tp
               and count_field(row,"false_negatives")==n-tp
               and all(count_field(row,e)==hist[e] for e in GT_EVENTS[1:]),"Size-summary counts differ")
        val=None if row["recall_percent"]=="" else float(row["recall_percent"])
        if n:
            verify(val is not None,"Missing size recall")
            check_pct(val,pct(tp,n))
        else:
            verify(val is None,"Undefined size recall must be blank")
        sizes[k]=dict(ground_truth=n,true_positives=tp,recall_percent=val)
    verify(set(sizes)==set(expected_sizes) and len(sizes)==800,"Expected 800 size rows")

    # Pair the exact annotated object (image + GT index), not unrelated class totals.
    expected_pair=Counter()
    expected_cracks={}
    for size in (320,480):
        for t in DETAIL:
            for gt,identity in identities.items():
                c=identity[0]
                if c>2:
                    continue
                a=details["Day 20",size,t,*gt]
                b=details["Day 25",size,t,*gt]
                x,y=a["event"]=="true_positive",b["event"]=="true_positive"
                state="both_matched" if x and y else "day20_only" if x else "day25_only" if y else "neither_matched"
                for group in (CLASSES[c],"weak classes"):
                    expected_pair[size,t,group,state]+=1
                if c==2:
                    expected_cracks[size,t,*gt]=(state,a,b)
    paired={}
    for row in csv_rows(run/"paired_weak_class_summary.csv"):
        k=(int(row["evaluation_resolution"]),float(row["threshold"]),row["class_group"])
        verify(k[0] in (320,480) and k[1] in DETAIL and k[2] in (*CLASSES[:3],"weak classes")
               and k not in paired,"Unexpected paired summary")
        vals={state:count_field(row,state) for state in STATES}
        verify(all(vals[state]==expected_pair[*k,state] for state in STATES),"Paired counts differ")
        n=sum(vals.values())
        a=vals["both_matched"]+vals["day20_only"]
        b=vals["both_matched"]+vals["day25_only"]
        verify(count_field(row,"ground_truth")==n and count_field(row,"day20_true_positives")==a
               and count_field(row,"day25_true_positives")==b and int(row["net_tp_change"])==b-a,
               "Paired summary does not reconcile")
        paired[k]=dict(ground_truth=n,**vals,day20_true_positives=a,day25_true_positives=b,net_tp_change=b-a)
    verify(set(paired)=={(s,t,g) for s in (320,480) for t in DETAIL for g in (*CLASSES[:3],"weak classes")},
           "Expected exactly 40 paired summary rows")

    seen=set()
    for row in csv_rows(run/"crack_paired_transitions.csv"):
        k=(int(row["evaluation_resolution"]),float(row["threshold"]),row["image"],int(row["gt_index"]))
        verify(k in expected_cracks and k not in seen,"Unexpected or duplicate crack transition")
        seen.add(k)
        state,a,b=expected_cracks[k]
        verify(row["transition"]==state and row["day20_event"]==a["event"] and row["day25_event"]==b["event"]
               and float(row["projected_area"])==a["area"] and float(row["projected_short_side"])==a["short"]
               and int(row["small"])==a["small"] and int(row["thin"])==a["thin"]
               and row["day20_example"]==a["example"] and row["day25_example"]==b["example"],
               "Crack transition disagrees with GT details")
    verify(seen==set(expected_cracks) and len(seen)==1770,"Expected 1,770 crack transition records")

    # Recorded Day 21 count checks must match fresh Day 26 values and status.
    baseline={}
    for row in csv_rows(run/"historical_baseline_check.csv"):
        s,t,g,field=int(row["evaluation_resolution"]),float(row["threshold"]),row["group"],row["metric"]
        c=int(row["class_id"]) if g=="class" else None
        k=(s,t,g,c,field)
        verify(s in (320,480) and t in THRESHOLDS and g in ("overall","class")
               and (c in range(6) if g=="class" else row["class_id"]=="")
               and field in COUNT_KEYS and k not in baseline,"Invalid or duplicate historical check")
        old,new=count_field(row,"day21_count"),count_field(row,"day26_count")
        current=classes["Day 20",s,t,c] if g=="class" else overall["Day 20",s,t]
        verify(new==current[field] and int(row["difference"])==new-old
               and int(row["match"])==int(old==new),"Historical check disagrees with results")
        baseline[k]=(old,new)
    expected={(s,t,g,c,m) for s in (320,480) for t in THRESHOLDS
              for g,ids in (("overall",(None,)),("class",tuple(range(6)))) for c in ids for m in COUNT_KEYS}
    verify(set(baseline)==expected and len(baseline)==840,"Expected 840 baseline checks")
    for s in (320,480):
        for t in THRESHOLDS:
            old={m:baseline[s,t,"overall",None,m][0] for m in COUNT_KEYS}
            verify(old["ground_truth"]==1744 and old["ground_truth"]==old["true_positives"]+old["false_negatives"]
                   and old["predictions"]==old["true_positives"]+old["false_positives"],"Historical overall counts invalid")
            for c,n in enumerate(COUNTS):
                v={m:baseline[s,t,"class",c,m][0] for m in COUNT_KEYS}
                verify(v["ground_truth"]==n and v["ground_truth"]==v["true_positives"]+v["false_negatives"]
                       and v["predictions"]==v["true_positives"]+v["false_positives"],"Historical class counts invalid")
            verify(all(old[m]==sum(baseline[s,t,"class",c,m][0] for c in range(6)) for m in COUNT_KEYS),
                   "Historical class sums disagree")
    diffs=sum(a!=b for a,b in baseline.values())
    verify(meta["historical_baseline_check"]==dict(status="different" if diffs else "match",checks=840,differences=diffs),
           "Historical baseline status differs")
    return sizes,paired,diffs


def plot_weak_sensitivity(classes,output):
    fig,axs=plt.subplots(1,3,figsize=(15,6.3))
    header(fig,"Weak-class confidence sensitivity",
           "Recall is computed from correctly matched GT objects (dent, scratch and crack); not class AP.",
           top=.77)
    fig.subplots_adjust(wspace=.28,bottom=.18)
    x=np.arange(len(THRESHOLDS))
    for cls,ax in enumerate(axs):
        for i,c in enumerate(CASES):
            ax.plot(x,[classes[*c,t,cls]["recall_percent"] for t in THRESHOLDS],
                    color=COLORS[i],marker="o",markersize=4,linewidth=2,label=LABELS[i])
        ax.set_title(f"{CLASSES[cls].title()} ({COUNTS[cls]} GT)")
        ax.set_xticks(x,[f"{t:.2f}" for t in THRESHOLDS],rotation=60,fontsize=8)
        ax.set_xlabel("Confidence")
        ax.set_ylim(0,100)
        grid_axis(ax)
    axs[0].set_ylabel("Recall (%)")
    fig.legend(*axs[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.52,.855),
               ncol=4,frameon=False)
    save(fig,output,"weak_class_confidence_recall.png")


def plot_crack_tradeoff(classes,output):
    fig,axs=plt.subplots(2,2,figsize=(12.4,8.8))
    header(fig,"Crack detection trade-off",
           "177 crack annotations per case. FP = retained crack predictions not correctly matched; zero FP alone is not success.",
           top=.79)
    fig.subplots_adjust(hspace=.45,wspace=.25,bottom=.12)
    x=np.arange(len(DETAIL))
    for j,size in enumerate((320,480)):
        for i,c in enumerate(CASES):
            if c[1]!=size:
                continue
            for k,metric in enumerate(("true_positives","false_positives")):
                ax=axs[k,j]
                vals=[classes[*c,t,2][metric] for t in DETAIL]
                ax.plot(x,vals,color=COLORS[i],marker="o",linewidth=2,label=LABELS[i])
                ax.set_xticks(x,[f"{t:.2f}" for t in DETAIL])
                ax.set_ylim(bottom=0)
                grid_axis(ax)
        axs[0,j].set_title(f"{size}px | Correct crack matches")
        axs[1,j].set_title(f"{size}px | Crack false positives")
        axs[1,j].set_xlabel("Confidence")
    axs[0,0].set_ylabel("True positives")
    axs[1,0].set_ylabel("False positives")
    axs[0,0].legend(frameon=False,loc="best")
    axs[0,1].legend(frameon=False,loc="best")
    save(fig,output,"crack_confidence_tradeoff.png")


def plot_paired(paired,output):
    fig,axs=plt.subplots(1,2,figsize=(15,7),sharey=True)
    header(fig,"Paired crack detection transitions",
           "Each threshold compares the same 177 cracks. Day 25 only = recovered; Day 20 only = lost match.",
           top=.76)
    fig.subplots_adjust(wspace=.12,bottom=.16)
    x=np.arange(len(DETAIL))
    state_colors=("#4d768e","#d78343","#16a89a","#cad1d9")
    names=("Both matched","Day 20 only","Day 25 only","Neither matched")
    for size,ax in zip((320,480),axs):
        bottom=np.zeros(len(DETAIL),dtype=int)
        for state,color,name in zip(STATES,state_colors,names):
            vals=np.array([paired[size,t,"crack"][state] for t in DETAIL])
            bars=ax.bar(x,vals,bottom=bottom,width=.68,color=color,label=name)
            # Show sizeable segments; small counts remain in the CSV and console.
            for bar,value,base in zip(bars,vals,bottom):
                if value>=6:
                    ax.text(bar.get_x()+bar.get_width()/2,base+value/2,str(value),
                            ha="center",va="center",fontsize=10,weight="bold",
                            color="white" if state!="neither_matched" else INK)
            bottom+=vals
        ax.set_xticks(x,[f"{t:.2f}" for t in DETAIL])
        ax.set_title(f"{size}px evaluation")
        ax.set_xlabel("Confidence")
        ax.set_ylim(0,190)
        grid_axis(ax)
    axs[0].set_ylabel("Crack annotations")
    fig.legend(*axs[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.52,.855),
               ncol=4,frameon=False)
    save(fig,output,"crack_paired_transitions.png")


def plot_geometry(sizes,output):
    fig,axs=plt.subplots(2,2,figsize=(13.4,9.1),sharey=True)
    header(fig,"Weak-class recall by projected geometry",
           "Confidence 0.25 | Same nominal 480px geometry for every model and resolution. Small and thin bins may overlap.",
           top=.79)
    fig.subplots_adjust(hspace=.4,wspace=.2,bottom=.12)
    x=np.arange(3)
    for j,size in enumerate((320,480)):
        for k,(strat,bucket,title) in enumerate((
                ("small","area < 1024","Small: area < 1,024 px²"),("thin","short side < 16","Thin: shorter side < 16 px"))):
            ax=axs[k,j]
            for i,model in enumerate(("Day 20","Day 25")):
                rows=[sizes[model,size,FIXED,g,strat,bucket] for g in CLASSES[:3]]
                vals=[r["recall_percent"] if r["recall_percent"] is not None else 0 for r in rows]
                bars=ax.bar(x+(i-.5)*.35,vals,.32,color=COLORS[CASES.index((model,size))],label=model)
                for bar,r in zip(bars,rows):
                    ax.annotate(f"{r['true_positives']}/{r['ground_truth']}" if r["ground_truth"] else "N/A",
                        (bar.get_x()+bar.get_width()/2,bar.get_height()),xytext=(0,4),
                        textcoords="offset points",ha="center",fontsize=8)
            ax.set_title(f"{size}px | {title}",fontsize=12)
            ax.set_xticks(x,[g.title() for g in CLASSES[:3]])
            ax.set_ylim(0,110)
            ax.legend(frameon=False,loc="upper right",fontsize=9)
            grid_axis(ax)
        axs[0,0].set_ylabel("Recall (%)")
        axs[1,0].set_ylabel("Recall (%)")
    save(fig,output,"weak_class_geometry_recall.png")


def print_summary(overall,classes,best,paired,sizes,diffs):
    print("\n===== CONTROLLED FIXED-CONFIDENCE METRICS =====")
    for t in (.20,.25):
        print(f"Confidence {t:.2f}")
        for c in CASES:
            r=overall[*c,t]
            print(f"{c[0]} / {c[1]}px | TP {r['true_positives']} | FP {r['false_positives']} | FN {r['false_negatives']} | "
                  f"P {r['precision_percent']:.2f}% | R {r['recall_percent']:.2f}% | F1 {r['f1_percent']:.2f}% | Weak R {r['weak_class_recall_percent']:.2f}%")
    print("\n===== BEST TESTED POOLED F1 =====")
    for c in CASES:
        r=overall[best[c]]
        print(f"{c[0]} / {c[1]}px | Conf {best[c][2]:.2f} | F1 {r['f1_percent']:.4f}% | Weak recall {r['weak_class_recall_percent']:.4f}%")
    print("\n===== SAME-RESOLUTION CLASS RECALL (CONF 0.25) =====")
    for size in (320,480):
        for cls in range(6):
            a,b=[classes[model,size,FIXED,cls] for model in ("Day 20","Day 25")]
            print(f"{size}px | {CLASSES[cls]} | TP {a['true_positives']} -> {b['true_positives']} / {COUNTS[cls]} | "
                  f"Recall {a['recall_percent']:.2f}% -> {b['recall_percent']:.2f}%")
    print("\n===== CRACK PAIRED TRANSITIONS =====")
    for size in (320,480):
        for t in DETAIL:
            r=paired[size,t,"crack"]
            a,b=[classes[model,size,t,2]["false_positives"] for model in ("Day 20","Day 25")]
            print(f"{size}px | Conf {t:.2f} | Both {r['both_matched']} | D20 only {r['day20_only']} | "
                  f"D25 only {r['day25_only']} | Neither {r['neither_matched']} | FP {a} -> {b}")
    print("\n===== WEAK-CLASS GEOMETRY (CONF 0.25) =====")
    for size in (320,480):
        for strat,bucket in (("small","area < 1024"),("thin","short side < 16")):
            for g in CLASSES[:3]:
                a,b=[sizes[model,size,FIXED,g,strat,bucket] for model in ("Day 20","Day 25")]
                print(f"{size}px | {g} | {bucket} | TP {a['true_positives']}/{a['ground_truth']} -> {b['true_positives']}/{b['ground_truth']}")
    if diffs:
        print(f"WARNING: {diffs} historical baseline count checks differ. Investigate before interpreting.")


def main():
    global BASELINE_LABEL
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,help="Completed full Day 26 evaluation folder.")
    parser.add_argument("--dry-run",action="store_true",help="Validate reports and print results without creating charts.")
    args=parser.parse_args()
    if args.run_dir:
        run=args.run_dir.resolve()
    else:
        candidates=[]
        for p in RUN.parent.glob(RUN.name+"*"):
            info=p/"experiment_settings.json"
            if info.is_file() and (p.name==RUN.name or (p.name.startswith(RUN.name+"_") and not p.name.startswith(RUN.name+"_smoke"))):
                candidates.append(p)
        verify(bool(candidates),"No completed Day 26 report directory found")
        run=max(candidates,key=lambda p:((p/"experiment_settings.json").stat().st_mtime_ns,p.name)).resolve()
    print("===== AUTOINSPECT AI - DAY 26 VISUALIZATION =====")
    print(f"Comparison report: {run}")
    overall,classes,events,best,meta=load_reports(run)
    sizes,paired,diffs=verify_detail_reports(run,overall,classes,events,meta)
    print("Verified: 48 overall, 288 class, 336 error, 34,880 annotation, 800 size, 40 paired, 1,770 crack transition and 840 baseline rows.")
    print(f"Historical Day 21 baseline check: {'different' if diffs else 'match'} ({diffs}/840 differences)")
    print_summary(overall,classes,best,paired,sizes,diffs)
    if args.dry_run:
        print("Dry run completed successfully! No charts created.")
        return
    if diffs:
        BASELINE_LABEL=f"Baseline differs: {diffs}/840"
    output=run/"charts"
    if output.exists() and any(output.iterdir()):
        output=run/f"charts_{datetime.now():%Y%m%d_%H%M%S_%f}"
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
    plot_weak_sensitivity(classes,output)
    plot_crack_tradeoff(classes,output)
    plot_paired(paired,output)
    plot_geometry(sizes,output)
    print(f"Charts saved to: {output}")
    print("Day 26 class-aware confidence visualization completed successfully!")


if __name__=="__main__":
    main()
