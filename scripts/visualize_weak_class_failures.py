"""Day 22: visualize saved weak-class failure diagnostics, without inference."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/processed/evaluation/day22_weak_class_failures"
THRESHOLDS = (.01, .05, .10, .20, .25)
NAMES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
COUNTS = (501, 728, 177, 135, 141, 62)
GROUPS = {**{n: (i,) for i, n in enumerate(NAMES)},
          "weak classes": (0, 1, 2), "all classes": tuple(range(6))}
BUCKETS = {"overall": ("all",), "small": ("area >= 1024", "area < 1024"),
           "thin": ("short side >= 16", "short side < 16")}
EVENTS = ("true_positive", "classification_error", "localization_error",
          "classification_and_localization_error", "missed_ground_truth")
EVENT_LABELS = ("Correct match", "Classification", "Localization",
                "Class + localization", "Missed ground truth")
EVENT_COLORS = ("#149D90", "#D79542", "#6886AC", "#AB6AA0", "#C85B57")
COLORS = ("#137B99", "#18AA9F", "#D48648", "#64748B")
INK, GRAY = "#18324C", "#5B6E80"
KEYS = ("ground_truth", "predictions", "true_positives", "false_positives", "false_negatives")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pct(n, d):
    return 100 * n / d if d else 0.0


def close(a, b, tol=.00011):
    a, b = float(a), float(b)
    return math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tol


def score(row):
    r = {k: int(row[k]) for k in KEYS}
    g, p, tp, fp, fn = (r[k] for k in KEYS)
    require(min(r.values()) >= 0 and g == tp+fn and p == tp+fp, "Inconsistent detection counts.")
    for key, expected in (("precision_percent", pct(tp,p)), ("recall_percent", pct(tp,g)),
                          ("f1_percent", pct(2*tp,2*tp+fp+fn))):
        require(close(row[key], expected), f"Incorrect {key}.")
        r[key] = float(row[key])
    return r


def load_reports(run):
    meta = json.loads((run / "experiment_settings.json").read_text(encoding="utf-8-sig"))
    expected = {"checkpoint": "data/processed/training/cpu_pilot_480_20pct_6epochs_scale01/weights/best.pt",
                "dataset_split": "validation", "smoke_test": False, "images_analyzed": 810,
                "ground_truth_annotations": 1744, "evaluation_resolution": 480,
                "inference_confidence": .01, "match_iou": .50, "lower_iou": .10,
                "nms_iou": .70, "max_det": 300, "device": "cpu", "small_area_threshold": 1024,
                "thin_short_side_threshold": 16, "baseline_check": "match"}
    require(all(meta.get(k) == v for k, v in expected.items())
            and tuple(meta["thresholds"]) == THRESHOLDS and not meta["baseline_differences"],
            "Use a completed full Day 22 run with the Day 21 baseline check matched.")
    overall, classes, details, sizes, transitions = {}, {}, {}, {}, {}
    for row in read_csv(run / "threshold_summary.csv"):
        t = float(row["threshold"])
        require(t in THRESHOLDS and t not in overall, "Duplicate/unexpected threshold.")
        r = score(row)
        r.update(weak_class_ground_truth=int(row["weak_class_ground_truth"]),
                 weak_class_true_positives=int(row["weak_class_true_positives"]),
                 weak_class_recall_percent=float(row["weak_class_recall_percent"]))
        require(r["ground_truth"] == 1744 and r["weak_class_ground_truth"] == 1406
                and 0 <= r["weak_class_true_positives"] <= min(1406,r["true_positives"])
                and close(r["weak_class_recall_percent"], pct(r["weak_class_true_positives"],1406)),
                "Unexpected overall/weak-class counts.")
        overall[t] = r
    require(set(overall) == set(THRESHOLDS), "Expected 5 overall rows.")
    for row in read_csv(run / "per_class_threshold_summary.csv"):
        t, c = float(row["threshold"]), int(row["class_id"])
        require(t in THRESHOLDS and 0 <= c < 6 and (t,c) not in classes
                and row["class"] == NAMES[c], "Unexpected class row.")
        r = score(row)
        require(r["ground_truth"] == COUNTS[c], "Wrong class annotation count.")
        classes[t,c] = r
    require(set(classes) == {(t,c) for t in THRESHOLDS for c in range(6)}, "Expected 30 class rows.")
    for t in THRESHOLDS:
        require(all(overall[t][k] == sum(classes[t,c][k] for c in range(6)) for k in KEYS)
                and overall[t]["weak_class_true_positives"] == sum(classes[t,c]["true_positives"] for c in range(3)),
                "Class sums differ from pooled counts.")
    for row in read_csv(run / "ground_truth_details.csv"):
        t, c = float(row["threshold"]), int(row["class_id"])
        k = (row["image"], int(row["gt_index"]))
        require(t in THRESHOLDS and 0 <= c < 6 and row["class"] == NAMES[c]
                and row["event"] in EVENTS and (k,t) not in details, "Unexpected GT row.")
        area, short = float(row["projected_area"]), float(row["projected_short_side"])
        width, height = float(row["projected_width"]), float(row["projected_height"])
        small, thin = int(row["small"]), int(row["thin"])
        any_iou, same_iou = float(row["best_any_iou"]), float(row["best_same_class_iou"])
        require(all(math.isfinite(v) and v > 0 for v in (area,short,width,height))
                and math.isclose(area,width*height,rel_tol=1e-8)
                and math.isclose(short,min(width,height),rel_tol=1e-8)
                and small == int(area < 1024) and thin == int(short < 16)
                and 0 <= same_iou <= any_iou <= 1.000001, "Invalid geometry/overlap record.")
        require(row["event"] != "true_positive" or same_iou >= .50, "Incorrect matched overlap.")
        details[k,t] = dict(c=c, event=row["event"], area=area, short=short, small=small, thin=thin,
                            any_iou=any_iou, same_iou=same_iou)
    keys = {k for k,t in details}
    require(len(keys)==1744 and len(details)==8720 and all((k,t) in details for k in keys for t in THRESHOLDS),
            "Expected 1744 unique annotations across all 5 thresholds.")
    for k in keys:
        base = details[k,.25]
        require(all(all(base[f]==details[k,t][f] for f in ("c","area","short","small","thin"))
                    for t in THRESHOLDS), "GT geometry changes with confidence.")
    for t in THRESHOLDS:
        for c in range(6):
            group = [details[k,t] for k in keys if details[k,t]["c"]==c]
            require(len(group)==COUNTS[c] and sum(r["event"]=="true_positive" for r in group)==classes[t,c]["true_positives"],
                    "Per-annotation counts differ from class report.")
    for row in read_csv(run / "size_stratified_recall.csv"):
        t, group, strat, bucket = float(row["threshold"]), row["class_group"], row["stratification"], row["bucket"]
        k=(t,group,strat,bucket)
        require(t in THRESHOLDS and group in GROUPS and strat in BUCKETS
                and bucket in BUCKETS[strat] and k not in sizes, "Unexpected size row.")
        selection = [details[g,t] for g in keys if details[g,t]["c"] in GROUPS[group]]
        if strat != "overall":
            selection = [r for r in selection if r[strat] == BUCKETS[strat].index(bucket)]
        hist = Counter(r["event"] for r in selection)
        n, tp = len(selection), hist["true_positive"]
        require(int(row["ground_truth"]) == n and int(row["true_positives"]) == tp
                and int(row["false_negatives"]) == n-tp
                and all(int(row[e]) == hist[e] for e in EVENTS[1:]),"Size-stratified counts differ from details.")
        require(close(row["recall_percent"],pct(tp,n)) if n else row["recall_percent"]=="",
                "Invalid size-stratified recall.")
        sizes[k] = dict(n=n,tp=tp,recall=pct(tp,n) if n else float("nan"),hist=hist)
    require(len(sizes)==200, "Expected 200 size-stratified rows.")
    for row in read_csv(run / "crack_threshold_transitions.csv"):
        k = (row["image"], int(row["gt_index"]))
        require(k in keys and details[k,.25]["c"]==2 and k not in transitions, "Unexpected crack record.")
        for t in THRESHOLDS:
            require(row[f"event_{t:.2f}"]==details[k,t]["event"], "Crack event differs from GT record.")
        correct = [t for t in THRESHOLDS if details[k,t]["event"]=="true_positive"]
        highest = float(row["highest_tested_correct_confidence"]) if row["highest_tested_correct_confidence"] else None
        require(highest==(max(correct) if correct else None), "Invalid highest tested confidence.")
        require(close(row["best_any_iou_at_0.01"],details[k,.01]["any_iou"])
                and close(row["best_same_class_iou_at_0.01"],details[k,.01]["same_iou"]),
                "Crack overlap summary mismatch.")
        transitions[k]=highest
    require(len(transitions)==177, "Expected 177 crack transition records.")
    return overall, classes, details, sizes, transitions


def setup():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK,
                         "axes.labelcolor":INK,"axes.edgecolor":INK,"xtick.color":INK,
                         "ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","figure.facecolor":"white","savefig.facecolor":"white"})


def header(fig,title,note):
    fig.suptitle("AutoInspect AI - "+title,x=.07,y=.97,ha="left",fontsize=22,weight="bold")
    fig.text(.07,.91,"Day 22 | Day 20 checkpoint | 480px | 810 validation images | 1,744 annotations",
             color=GRAY,fontsize=10.5)
    fig.text(.07,.035,note,color=GRAY,fontsize=9.5,wrap=True)
    fig.subplots_adjust(left=.10,right=.96,top=.78,bottom=.16)


def grid(ax):
    ax.grid(axis="y",color="#E1E7EE",linewidth=.8)
    ax.set_axisbelow(True)


def save(fig,out,name):
    fig.savefig(out/name,dpi=170,bbox_inches="tight",pad_inches=.25)
    plt.close(fig)
    print("Saved:",name)


def recall_curve(overall,classes,out):
    fig,ax=plt.subplots(figsize=(11,6.3))
    header(fig,"Weak-class confidence sensitivity",
           "Diagnostic recall at match IoU 0.50. Weak-class recall pools dent, scratch and crack annotations.")
    for c in range(3):
        ax.plot(THRESHOLDS,[classes[t,c]["recall_percent"] for t in THRESHOLDS],
                color=COLORS[c],marker="o",lw=2.2,label=NAMES[c].title())
    ax.plot(THRESHOLDS,[overall[t]["weak_class_recall_percent"] for t in THRESHOLDS],
            color=COLORS[3],marker="s",ls="--",lw=2,label="Weak-class pooled")
    ax.set(xlabel="Confidence threshold",ylabel="Recall (%)",ylim=(0,105),xticks=THRESHOLDS)
    ax.legend(ncol=4,loc="upper center",bbox_to_anchor=(.5,1.15),frameon=False)
    grid(ax);save(fig,out,"weak_class_confidence_recall.png")


def crack_errors(sizes,out):
    fig,ax=plt.subplots(figsize=(11,6.3))
    header(fig,"Crack diagnostic outcomes",
           "Each of the 177 crack ground truths has exactly one event at each tested confidence.")
    fig.subplots_adjust(top=.74)
    x=np.arange(len(THRESHOLDS));bottom=np.zeros(len(x))
    for event,label,color in zip(EVENTS,EVENT_LABELS,EVENT_COLORS):
        values=np.array([sizes[t,"crack","overall","all"]["hist"][event] for t in THRESHOLDS])
        bars=ax.bar(x,values,bottom=bottom,color=color,label=label,width=.66)
        for bar,value,base in zip(bars,values,bottom):
            if value>=8:
                ax.text(bar.get_x()+bar.get_width()/2,base+value/2,str(value),
                        ha="center",va="center",color="white",fontsize=10,weight="bold")
        bottom+=values
    ax.set(xticks=x,xticklabels=[f"{t:.2f}" for t in THRESHOLDS],xlabel="Confidence threshold",
           ylabel="Crack annotation count",ylim=(0,190))
    ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,1.17),frameon=False)
    grid(ax);save(fig,out,"crack_error_breakdown.png")


def stratified(sizes,out,strat):
    is_area=strat=="small"
    fig,axs=plt.subplots(1,2,figsize=(12.5,6.5),sharey=True)
    title="Recall by projected box area" if is_area else "Recall by projected shorter side"
    note=("Project-specific boundary: projected area < 1,024 px²; not COCO size-specific AP."
          if is_area else "Project-specific boundary: shorter projected side < 16 px. Not physical crack width.")
    header(fig,title,note)
    fig.subplots_adjust(top=.75,wspace=.20,bottom=.16)
    x=np.arange(3)
    for ax,t in zip(axs,(.01,.25)):
        for b,bucket in enumerate(BUCKETS[strat]):
            records=[sizes[t,name,strat,bucket] for name in NAMES[:3]]
            ys=[r["recall"] if r["n"] else 0 for r in records]
            bars=ax.bar(x+(b-.5)*.35,ys,.32,label=bucket,color=("#6483A3","#17A99B")[b])
            for bar,r,y in zip(bars,records,ys):
                label=f"{r['tp']}/{r['n']}" if r["n"] else "N/A"
                ax.text(bar.get_x()+bar.get_width()/2,y+2,label,ha="center",fontsize=8)
        ax.set(xticks=x,xticklabels=[n.title() for n in NAMES[:3]],ylim=(0,115),
               title=f"Confidence {t:.2f}")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=9)
        grid(ax)
    axs[0].set_ylabel("Recall (%)")
    save(fig,out,"weak_class_area_recall.png" if is_area else "weak_class_thin_recall.png")


def recovery(transitions,out):
    counts=Counter(transitions.values())
    fig,ax=plt.subplots(figsize=(11,6.2))
    header(fig,"Crack recovery across confidence settings",
           "Each crack is counted once, at its highest tested confidence with a correct match; not its raw score.")
    labels=[f"{t:.2f}" for t in THRESHOLDS]+["Never matched"]
    vals=[counts[t] for t in THRESHOLDS]+[counts[None]]
    bars=ax.bar(labels,vals,color=["#149D90"]*5+["#C85B57"],width=.65)
    ax.bar_label(bars,labels=[f"{n} ({pct(n,177):.1f}%)" for n in vals],padding=4,fontsize=10)
    ax.set(ylabel="Crack annotation count",xlabel="Highest tested correct-match confidence",ylim=(0,200))
    grid(ax);save(fig,out,"crack_confidence_recovery.png")


def overlap(details,out):
    fig,ax=plt.subplots(figsize=(11,6.2))
    header(fig,"Crack overlap at minimum confidence",
           "Retained post-NMS predictions only. Independent best IoU is not one-to-one matching or raw model output.")
    cracks=[r for (k,t),r in details.items() if t==.01 and r["c"]==2]
    bins=np.linspace(0,1,11)
    for field,col,label in (("any_iou","#6483A3","Any predicted class"),("same_iou","#149D90","Crack predictions only")):
        ax.hist([min(1,r[field]) for r in cracks],bins=bins,histtype="step",lw=2.5,color=col,label=label)
    ax.axvline(.50,color="#D48648",ls="--",label="Match IoU 0.50")
    ax.set(xlabel="Best IoU with retained prediction",ylabel="Crack annotation count",xlim=(0,1),ylim=(0,188))
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.13),ncol=3,frameon=False)
    grid(ax);save(fig,out,"crack_best_overlap_distribution.png")


def geometry(details,out):
    fig,ax=plt.subplots(figsize=(11,6.5))
    header(fig,"Crack geometry and detection outcomes",
           "Projected rectangular GT dimensions at 480px; confidence 0.01. This is not physical damage severity.")
    cracks=[r for (k,t),r in details.items() if t==.01 and r["c"]==2]
    for matched,col,label in ((False,"#C85B57","Not correctly matched"),(True,"#149D90","Correct match")):
        pts=[r for r in cracks if (r["event"]=="true_positive")==matched]
        ax.scatter([r["area"] for r in pts],[r["short"] for r in pts],s=32,c=col,alpha=.72,
                   edgecolors="white",linewidths=.35,label=f"{label} ({len(pts)})")
    ax.axvline(1024,color=GRAY,ls="--",lw=1.2,label="Small boundary")
    ax.axhline(16,color="#D48648",ls=":",lw=1.5,label="Thin boundary")
    ax.set(xscale="log",yscale="log",xlabel="Projected box area (px²)",ylabel="Projected shorter side (px)")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.14),ncol=2,frameon=False,fontsize=9)
    ax.grid(color="#E1E7EE",alpha=.6);ax.set_axisbelow(True)
    save(fig,out,"crack_geometry_vs_detection.png")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=RUN)
    parser.add_argument("--dry-run",action="store_true",help="Validate reports without drawing charts.")
    args=parser.parse_args()
    overall,classes,details,sizes,transitions=load_reports(args.run_dir)
    print("===== AUTOINSPECT AI - DAY 22 VISUALIZATION =====")
    print("Verified: 5 overall, 30 class, 8720 annotation, 200 size and 177 crack transition rows.")
    print("Historical Day 21 baseline check: match")
    if args.dry_run:
        print("Visualization dry run completed successfully!")
        return
    out=args.run_dir/"charts";out.mkdir(exist_ok=True)
    setup()
    recall_curve(overall,classes,out)
    crack_errors(sizes,out)
    stratified(sizes,out,"small")
    stratified(sizes,out,"thin")
    recovery(transitions,out)
    overlap(details,out)
    geometry(details,out)
    print("\n===== CRACK RECALL BY CONFIDENCE =====")
    for t in THRESHOLDS:
        r=classes[t,2]
        print(f"Conf {t:.2f} | TP {r['true_positives']}/177 | Recall {r['recall_percent']:.2f}% | FP {r['false_positives']}")
    print("\n===== CRACK RECOVERY =====")
    never=sum(t is None for t in transitions.values())
    print(f"Correctly matched at any tested threshold: {177-never}/177")
    print(f"Never correctly matched: {never}/177")
    print("\n===== CRACK OUTCOMES AT CONFIDENCE 0.25 =====")
    for event in EVENTS:
        print(f"{event}: {sizes[.25,'crack','overall','all']['hist'][event]}")
    print("\n===== SIZE-STRATIFIED RECALL (CONF 0.25) =====")
    for name in NAMES[:3]:
        for strat in ("small","thin"):
            for bucket in BUCKETS[strat]:
                r=sizes[.25,name,strat,bucket]
                print(f"{name} | {bucket} | TP {r['tp']}/{r['n']} | "+
                      (f"Recall {r['recall']:.2f}%" if r["n"] else "Recall N/A"))
    print(f"Charts saved to: {out}")
    print("Day 22 weak-class failure visualization completed successfully!")


if __name__=="__main__":
    main()
