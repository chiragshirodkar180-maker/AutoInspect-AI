"""AutoInspect AI — Day 31: verify and visualize full confidence diagnostics.

Reads saved reports only. No inference, training, label edits or TEST evaluation.
Run from the project root: python scripts/visualize_crack_focused_confidence.py
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import compare_crack_focused_confidence as audit
import visualize_class_aware_confidence as old

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS, SIZES, T, DETAIL = audit.MODELS, audit.RESOLUTIONS, audit.THRESHOLDS, audit.DETAIL_THRESHOLDS
NAMES, COUNTS, FIXED = audit.NAMES, audit.COUNTS, audit.FIXED
CASES = tuple((m, s) for m in MODELS for s in SIZES)
KEYS = {(*c, t) for c in CASES for t in T}
COLORS = ("#96aabb", "#4b769f", "#139693")
INK, GRAY = "#173149", "#617383"
EVENTS = ("true_positive", *old.ERRORS)
require = audit.require


def reconcile(run, filename, expected, keys):
    """Compare each saved row to its reconstructed counterpart, without relying on row order."""
    def identity(row):
        return tuple(str(row[k]) for k in keys)
    # CSV output uses Python's standard str(float) representation throughout.
    target = {identity(r): r for r in expected}
    require(len(target) == len(expected), f"Duplicate reconstructed key: {filename}")
    seen = set()
    for row in audit.read_csv(run / filename):
        k = identity(row)
        require(k in target and k not in seen, f"Unexpected/duplicate key in {filename}: {k}")
        seen.add(k)
        for field, val in target[k].items():
            got = row[field]
            if isinstance(val, float):
                require(math.isfinite(float(got)) and abs(float(got)-val) <= 0.00000001 * max(1, abs(val)),
                        f"{filename}: {field} differs for {k}")
            else:
                require(got == str(val), f"{filename}: {field} differs for {k}")
    require(seen == set(target), f"Missing rows in {filename}")
    return len(seen)


def load_reports(run, day26_dir=None):
    meta = audit.read_json(run / "experiment_settings.json")
    expected = dict(day=31, dataset_split="validation", smoke_test=False, models=list(MODELS),
                    evaluation_resolutions=list(SIZES), thresholds=list(T), detail_thresholds=list(DETAIL),
                    fixed_comparison_threshold=FIXED, inference_confidence=.01, match_iou=.5,
                    lower_iou=.1, nms_iou=.7, max_det=300, device="cpu",
                    geometry_projection=480, small_area_threshold=1024, thin_short_side_threshold=16,
                    original_validation_images=810, original_validation_annotations=1744,
                    evaluated_images=810, evaluated_annotations=1744,
                    evaluated_class_counts=dict(zip(NAMES, COUNTS)),
                    protected_input_files_unchanged=True, label_hashes_unchanged=True)
    for k,v in expected.items():
        require(meta.get(k)==v, f"Unexpected full evaluation setting: {k}")
    require(len(meta["cases"])==6 and
            {(r["model"], int(r["evaluation_resolution"])) for r in meta["cases"]}==set(CASES),
            "Missing or duplicate case metadata")
    for r in meta["cases"]:
        require(r["images_analyzed"]==810 and r["ground_truth_annotations"]==1744 and
                r["checkpoint"].replace("\\","/")==audit.CHECKPOINTS[r["model"]].relative_to(audit.ROOT).as_posix(),
                "Case metadata differs")
    require(set(meta["checkpoint_sha256"])==set(MODELS), "Checkpoint hash identities differ")

    raw_o = audit.read_csv(run/"checkpoint_threshold_comparison.csv")
    raw_c = audit.read_csv(run/"per_class_threshold_comparison.csv")
    oc, cc = audit.validate_tables(raw_o, raw_c, MODELS)
    oi = {audit.case_key(r): {**r, **old.parse_overall(r), "threshold":float(r["threshold"]),
                             "evaluation_resolution":int(r["evaluation_resolution"])} for r in raw_o}
    ci = {(*audit.case_key(r),int(r["class_id"])): {**r, **old.parse_score(r),
          "threshold":float(r["threshold"]), "evaluation_resolution":int(r["evaluation_resolution"]),
          "class_id":int(r["class_id"])} for r in raw_c}

    errors={}
    for r in audit.read_csv(run/"error_type_comparison.csv"):
        k=(*audit.case_key(r),r["error_type"])
        require(k[:3] in KEYS and k[3] in EVENTS and k not in errors and int(r["count"])>=0,
                "Unexpected or duplicate error row")
        errors[k]=int(r["count"])
    require(set(errors)=={(*k,e) for k in KEYS for e in EVENTS},"Incomplete error report")
    for k,r in oi.items():
        pair=sum(errors[*k,e] for e in old.ERRORS[:3])
        require(errors[*k,"true_positive"]==r["true_positives"] and
                pair+errors[*k,"extra_overlapping_prediction"]+errors[*k,"unmatched_prediction"]==r["false_positives"] and
                pair+errors[*k,"missed_ground_truth"]==r["false_negatives"],"Error totals differ")

    best={c:max((oi[*c,t] for t in T),key=audit.previous.rank) for c in CASES}
    best_crack={c:max((ci[*c,t,2] for t in T),key=audit.previous.rank) for c in CASES}
    core=("model","evaluation_resolution","threshold")
    reconcile(run,"fixed_threshold_comparison.csv",[oi[*c,FIXED] for c in CASES],core)
    reconcile(run,"best_operating_points.csv",list(best.values()),core)
    reconcile(run,"best_crack_operating_points.csv",list(best_crack.values()),(*core,"class_id"))
    effects=audit.fixed_effects(oi,ci)
    reconcile(run,"fixed_threshold_effect.csv",effects,
              ("baseline_model","candidate_model","evaluation_resolution","threshold","scope","metric"))

    # Every annotation must have one event in each of the 30 detailed cases.
    details, seen, identities, group_ids, stats = [],set(),{}, {}, Counter()
    detail_cases={(*c,t) for c in CASES for t in DETAIL}
    for row in audit.read_csv(run/"ground_truth_details.csv"):
        k=audit.case_key(row)
        require(k in detail_cases, "Unexpected detailed case")
        r={**row, "evaluation_resolution":k[1],"threshold":k[2]}
        for f in ("gt_index","class_id","image_width","image_height","small","thin"):
            r[f]=int(row[f])
        for f in ("projected_area","projected_short_side"):
            r[f]=float(row[f])
        c=r["class_id"]
        require(0<=c<6 and r["class"]==NAMES[c] and r["event"] in audit.GT_EVENTS,
                "Invalid GT class or event")
        require(r["image"] and r["gt_index"]>=0 and r["image_width"]>0 and r["image_height"]>0
                and all(math.isfinite(r[f]) and r[f]>0 for f in ("projected_area","projected_short_side"))
                and r["small"]==int(r["projected_area"]<1024) and r["thin"]==int(r["projected_short_side"]<16),
                "Invalid nominal geometry")
        identity=(r["image"],r["gt_index"])
        fields=tuple(r[f] for f in ("class_id","image_width","image_height","projected_area",
                                    "projected_short_side","small","thin"))
        require(identities.setdefault(identity,fields)==fields,"GT geometry/identity differs")
        require((*k,*identity) not in seen,"Duplicate GT event")
        seen.add((*k,*identity))
        group_ids.setdefault(k,set()).add(identity)
        if r["example_image"]:
            example=(run/r["example_image"]).resolve()
            require(c==2 and k[2]==FIXED and example.is_relative_to(run.resolve()) and example.is_file(),
                    "Invalid or missing crack example")
        stats[*k,c,r["event"]]+=1
        details.append(r)
    require(len(details)==52320 and len(identities)==1744 and set(group_ids)==detail_cases,
            "Incomplete GT details")
    require(tuple(sum(v[0]==c for v in identities.values()) for c in range(6))==COUNTS,
            "GT class identities differ")
    for k in detail_cases:
        require(group_ids[k]==set(identities),"GT identities differ between detailed cases")
        for c in range(6):
            require(stats[*k,c,"true_positive"]==ci[*k,c]["true_positives"] and
                    sum(stats[*k,c,e] for e in audit.GT_EVENTS)==COUNTS[c],"GT counts disagree")
        for e in audit.GT_EVENTS:
            require(sum(stats[*k,c,e] for c in range(6))==errors[*k,e],"GT event sums disagree")

    with audit.day26_protocol():
        sizes=audit.previous.size_summary(details)
    geom=audit.exclusive_crack_geometry(details,ci)
    paired,cracks,patterns=audit.paired_transitions(details,ci,oi)
    pairkey=("baseline_model","candidate_model","evaluation_resolution","threshold")
    for filename, rows, keys in (
        ("size_stratified_recall.csv",sizes,(*core,"class_group","stratification","bucket")),
        ("crack_geometry_recall.csv",geom,(*core,"stratum")),
        ("paired_weak_class_summary.csv",paired,(*pairkey,"class_group")),
        ("crack_paired_transitions.csv",cracks,(*pairkey,"image","gt_index")),
        ("three_model_match_patterns.csv",patterns,("evaluation_resolution","threshold","class_group",
                                                  "day20_matched","day25_matched","day30_matched")),
    ):
        reconcile(run,filename,rows,keys)

    historical_o,historical_c=audit.load_day26(
        day26_dir or Path(meta["day26_dir"]),meta["checkpoint_sha256"],
        meta["validation_manifest_sha256"],meta["validation_label_sha256"],
        meta["pytorch_version"],meta["ultralytics_version"])
    baseline=audit.baseline_rows(oc,cc,historical_o,historical_c)
    reconcile(run,"historical_baseline_check.csv",baseline,(*core,"scope","class_id","metric"))
    diffs=sum(not r["match"] for r in baseline)
    require(meta["historical_baseline_check"]==dict(status="different" if diffs else "match",
                                                   checks=1680,differences=diffs),
            "Historical count status differs")
    require(diffs==0,"Historical Day 26 counts differ. Investigate before plotting.")
    return oi,ci,errors,best,best_crack,geom,paired,patterns


def setup():
    old.setup()
    plt.rcParams.update({"font.size":11,"text.color":INK,"axes.labelcolor":INK})


def figure(title,note,rows=1,cols=2,figsize=(13,6.6),top=.77):
    fig,axs=plt.subplots(rows,cols,figsize=figsize,squeeze=False)
    fig.suptitle("AutoInspect AI - "+title,x=.065,y=.965,ha="left",fontsize=23,weight="bold")
    fig.text(.065,.899,"Day 31 | 810 validation images, 1,744 annotations | Match IoU 0.50",
             fontsize=11,color=GRAY)
    fig.text(.065,.035,note,fontsize=10,color=GRAY,wrap=True)
    fig.subplots_adjust(left=.10,right=.96,top=min(top,.76),bottom=.15,hspace=.52,wspace=.27)
    return fig,axs


def grid(ax):
    old.grid_axis(ax)


def legend(fig,ax,ncol=3):
    fig.legend(*ax.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.52,.87),
               frameon=False,ncol=ncol,fontsize=11)


def same_y(axes):
    limits=[a.get_ylim() for a in axes]
    for a in axes:
        a.set_ylim(min(v[0] for v in limits),max(v[1] for v in limits))


def save(fig,out,name):
    old.save(fig,out,name+".png")


def lines(ax,series,metric,ts=T,markers=True):
    x=np.arange(len(ts))
    for i,m in enumerate(MODELS):
        ax.plot(x,[series(m,t)[metric] for t in ts],color=COLORS[i],label=m,
                marker="o" if markers else None,markersize=4,linewidth=2.1)
    ax.set_xticks(x,[f"{t:.2f}" for t in ts],rotation=45 if len(ts)>6 else 0,fontsize=9)
    ax.set_xlabel("Confidence threshold")
    ax.set_ylim(bottom=0)
    grid(ax)


def bars(ax,labels,series,fmt="%.2f",ylabel=None):
    x=np.arange(len(labels)); w=.25
    for i,m in enumerate(MODELS):
        b=ax.bar(x+(i-1)*w,series(m),w*.92,color=COLORS[i],label=m)
        ax.bar_label(b,fmt=fmt,padding=3,fontsize=8.5)
    ax.set_xticks(x,labels)
    ax.set_ylim(0,max(1,ax.get_ylim()[1])*1.17)
    if ylabel: ax.set_ylabel(ylabel)
    grid(ax)


def plot_pooled(oi,out):
    fig,axs=figure("Pooled F1 across confidence thresholds",
        "One low-confidence inference per image; later thresholds filter retained predictions. "
        "F1 is pooled object matching, not mAP.",figsize=(14,6.4))
    for j,s in enumerate(SIZES):
        ax=axs[0,j]
        lines(ax,lambda m,t:oi[m,s,t],"f1_percent")
        ax.set_title(f"{s}px evaluation"); ax.set_ylabel("Pooled F1 (%)")
    same_y(axs[0]); legend(fig,axs[0,0]); save(fig,out,"pooled_f1_confidence")

    fig,axs=figure("Precision and recall across confidence thresholds",
        "Pooled counts from the same validation annotations. These are fixed-threshold metrics, not Ultralytics AP metrics.",
        2,2,(14,9.3),.80)
    for i,metric in enumerate(("precision_percent","recall_percent")):
        for j,s in enumerate(SIZES):
            ax=axs[i,j]; lines(ax,lambda m,t:oi[m,s,t],metric)
            ax.set_title(f"{s}px | {metric.split('_')[0].title()}"); ax.set_ylabel("Percent"); ax.set_ylim(0,105)
    legend(fig,axs[0,0]); save(fig,out,"precision_recall_confidence")

    fig,axs=figure("Fixed-confidence detection metrics",
        "Confidence 0.25 | Weak recall pools dent, scratch and crack ground truth. Metrics use IoU 0.50 matching.",
        figsize=(15,6.5))
    fields=audit.METRICS
    for j,s in enumerate(SIZES):
        ax=axs[0,j]; bars(ax,["Precision","Recall","F1","Weak recall"],
                         lambda m:[oi[m,s,FIXED][f] for f in fields],ylabel="Percent")
        ax.set_title(f"{s}px evaluation")
    same_y(axs[0]); legend(fig,axs[0,0]); save(fig,out,"fixed_threshold_metrics")

    fig,axs=figure("Fixed-confidence detection counts",
        "Confidence 0.25 | TP: correct match; FP: unmatched prediction; FN: unmatched ground truth. TP + FN = 1,744.",
        figsize=(14,6.4))
    for j,s in enumerate(SIZES):
        ax=axs[0,j]; bars(ax,["TP","FP","FN"],lambda m:[oi[m,s,FIXED][k] for k in audit.COUNT_KEYS[2:]],
                         "%.0f","Count"); ax.set_title(f"{s}px evaluation")
    same_y(axs[0]); legend(fig,axs[0,0]); save(fig,out,"fixed_threshold_counts")


def plot_best(best,best_crack,out):
    for source,title,name,label,note in (
        (best,"Best tested pooled F1","best_pooled_operating_points","Pooled F1 (%)",
         "Each bar uses its own best tested validation threshold; this is not an independent test result."),
        (best_crack,"Best tested crack F1","best_crack_operating_points","Crack F1 (%)",
         "Crack-only F1 at its best tested threshold. Low absolute F1 still indicates weak performance."),
    ):
        fig,axs=figure(title,note,1,1,(10.5,6.4))
        ax=axs[0,0]; x=np.arange(2)
        for i,m in enumerate(MODELS):
            rows=[source[m,s] for s in SIZES]
            b=ax.bar(x+(i-1)*.24,[r["f1_percent"] for r in rows],.22,color=COLORS[i],label=m)
            ax.bar_label(b,labels=[f"{r['f1_percent']:.2f}%\nconf {r['threshold']:.2f}" for r in rows],
                         padding=4,fontsize=10)
        ax.set_xticks(x,["320px","480px"]); ax.set_ylabel(label); ax.set_ylim(0,ax.get_ylim()[1]*1.25)
        grid(ax); legend(fig,ax); save(fig,out,name)


def plot_weak(oi,ci,out):
    fig,axs=figure("Weak-class confidence sensitivity",
        "Dent, scratch and crack recall use the original GT class denominators; pooled weak recall weights annotations, not classes.",
        2,2,(14,9.5),.81)
    for j,s in enumerate(SIZES):
        ax=axs[0,j]; lines(ax,lambda m,t:oi[m,s,t],"weak_class_recall_percent")
        ax.set_title(f"{s}px | Weak-class pooled recall"); ax.set_ylabel("Recall (%)")
        ax=axs[1,j]; lines(ax,lambda m,t:ci[m,s,t,2],"recall_percent")
        ax.set_title(f"{s}px | Crack recall (177 GT)"); ax.set_ylabel("Recall (%)")
    for row in axs: same_y(row)
    legend(fig,axs[0,0]); save(fig,out,"weak_and_crack_confidence_recall")

    fig,axs=figure("Per-class recall at confidence 0.25",
        "Recall = correctly matched class annotations / original validation class annotations. Not class AP.",
        1,2,(16,7))
    for j,s in enumerate(SIZES):
        ax=axs[0,j]; bars(ax,[f"{n.title()}\n(n={c})" for n,c in zip(NAMES,COUNTS)],
                          lambda m:[ci[m,s,FIXED,c]["recall_percent"] for c in range(6)],fmt="%.1f",ylabel="Recall (%)")
        ax.tick_params(axis="x",labelsize=8); ax.set_title(f"{s}px evaluation")
    same_y(axs[0]); legend(fig,axs[0,0]); save(fig,out,"per_class_fixed_recall")

    fig,axs=figure("Crack detection trade-off",
        "177 crack annotations per case. Lower confidence may recover cracks but can also admit many false positives.",
        2,2,(14,9),.80)
    for j,s in enumerate(SIZES):
        for i,(metric,label) in enumerate((("true_positives","Correct crack matches"),("false_positives","Crack false positives"))):
            ax=axs[i,j]; lines(ax,lambda m,t:ci[m,s,t,2],metric,DETAIL)
            ax.set_title(f"{s}px | {label}"); ax.set_ylabel("Count")
    for row in axs: same_y(row)
    legend(fig,axs[0,0]); save(fig,out,"crack_confidence_tradeoff")

    fig,axs=figure("Crack false-positive versus recall trade-off",
        "Points denote tested confidence thresholds; desirable direction is higher recall with fewer false positives. "
        "Logarithmic-like symmetric scale includes zero FP.",figsize=(14,6.5))
    for j,s in enumerate(SIZES):
        ax=axs[0,j]
        for i,m in enumerate(MODELS):
            r=[ci[m,s,t,2] for t in T]
            ax.plot([v["false_positives"] for v in r],[v["recall_percent"] for v in r],
                    color=COLORS[i],marker="o",markersize=4,label=m)
            q=ci[m,s,FIXED,2]
            ax.scatter(q["false_positives"],q["recall_percent"],s=90,facecolors="none",
                       edgecolors=COLORS[i],linewidths=2)
        ax.set_xscale("symlog",linthresh=1); ax.set_xlim(left=0); ax.set_ylim(bottom=0)
        ax.set_title(f"{s}px | circles highlight 0.25"); ax.set_xlabel("Crack false positives")
        ax.set_ylabel("Crack recall (%)"); grid(ax)
    same_y(axs[0]); maxx=max(ax.get_xlim()[1] for ax in axs[0])
    for ax in axs[0]: ax.set_xlim(0,maxx)
    legend(fig,axs[0,0]); save(fig,out,"crack_recall_false_positive_tradeoff")


def plot_geometry(geom,out):
    table={(r["model"],r["evaluation_resolution"],r["threshold"],r["stratum"]):r for r in geom}
    fig,axs=figure("Crack recall by projected geometry",
        "Confidence 0.10 | Exclusive strata at nominal 480px: small area < 1,024 px²; thin shorter side < 16px. "
        "Labels are TP / GT; N/A denotes empty strata.",figsize=(15,6.6))
    labels=["Small and thin","Small only","Thin only","Neither"]; x=np.arange(4); w=.25
    for j,s in enumerate(SIZES):
        ax=axs[0,j]
        for i,m in enumerate(MODELS):
            rows=[table[m,s,.10,g] for g in audit.STRATA]
            b=ax.bar(x+(i-1)*w,[float(r["recall_percent"]) if r["ground_truth"] else 0 for r in rows],
                     w*.92,color=COLORS[i],label=m)
            ax.bar_label(b,labels=[f"{r['true_positives']}/{r['ground_truth']}" if r["ground_truth"] else "N/A"
                                 for r in rows],padding=3,fontsize=7.5)
        ax.set_xticks(x,labels,fontsize=9); ax.set_ylabel("Crack recall (%)")
        ax.set_title(f"{s}px evaluation"); ax.set_ylim(0,max(1,ax.get_ylim()[1])*1.25); grid(ax)
    same_y(axs[0]); legend(fig,axs[0,0]); save(fig,out,"crack_geometry_recall")


def plot_transitions(paired,patterns,out):
    p={(r["baseline_model"],r["candidate_model"],r["evaluation_resolution"],r["threshold"],r["class_group"]):r
       for r in paired}
    fig,axs=figure("Paired crack detection transitions",
        "Same annotated object matched in both models, only the baseline, only Day 30, or neither. "
        "Counts are descriptive; segments below 10 are unlabeled (see CSV).",2,2,(15,9),.80)
    states=("both_matched","baseline_only","candidate_only","neither_matched")
    cols=("#4b769f","#d38d4d","#139693","#c6d1db")
    labels=("Both matched","Baseline only","Day 30 only","Neither")
    x=np.arange(len(DETAIL))
    for i,base in enumerate(MODELS[:2]):
        for j,s in enumerate(SIZES):
            ax=axs[i,j]; bottom=np.zeros(len(DETAIL))
            for state,color,label in zip(states,cols,labels):
                v=np.array([p[base,"Day 30",s,t,"crack"][state] for t in DETAIL])
                b=ax.bar(x,v,bottom=bottom,color=color,label=label,width=.67)
                ax.bar_label(b,labels=[str(n) if n>=10 else "" for n in v],label_type="center",
                             fontsize=9,color=INK if state=="neither_matched" else "white")
                bottom+=v
            ax.set_xticks(x,[f"{t:.2f}" for t in DETAIL]); ax.set_ylabel("Crack annotations")
            ax.set_title(f"{base} vs Day 30 | {s}px"); ax.set_ylim(0,190); ax.set_xlabel("Confidence"); grid(ax)
    legend(fig,axs[0,0],4); save(fig,out,"crack_paired_transitions")

    fig,axs=figure("Weak-class paired match changes",
        "Net TP change = candidate-only matches minus baseline-only matches. "
        "All comparisons use the same validation annotations and the same threshold.",
        figsize=(14,6.5))
    for j,s in enumerate(SIZES):
        ax=axs[0,j]
        for i,base in enumerate(MODELS[:2]):
            ax.plot(x,[p[base,"Day 30",s,t,"weak classes"]["net_tp_change"] for t in DETAIL],
                    color=COLORS[i],marker="o",label=f"Day 30 vs {base}")
        ax.axhline(0,color=GRAY,lw=1); ax.set_xticks(x,[f"{t:.2f}" for t in DETAIL])
        ax.set_xlabel("Confidence"); ax.set_ylabel("Net weak-class TP change")
        ax.set_title(f"{s}px evaluation"); grid(ax)
    same_y(axs[0]); legend(fig,axs[0,0],2); save(fig,out,"paired_weak_class_changes")

    fig,axs=figure("Three-model crack match patterns",
        "Confidence 0.10 | Each of the 177 cracks belongs to exactly one pattern. "
        "A tick in the pattern label denotes a correct match by that checkpoint.",figsize=(14,7))
    from itertools import product
    states=list(product((0,1),repeat=3))
    table={(r["evaluation_resolution"],r["threshold"],r["class_group"],
            r["day20_matched"],r["day25_matched"],r["day30_matched"]):r["count"] for r in patterns}
    names=[" + ".join(m.replace("Day ","D") for m,b in zip(MODELS,state) if b) or "None" for state in states]
    for j,s in enumerate(SIZES):
        ax=axs[0,j]; v=[table[s,.10,"crack",*state] for state in states]
        b=ax.barh(names,v,color=[COLORS[2] if state[-1] else COLORS[0] for state in states])
        ax.bar_label(b,padding=4,fontsize=10); ax.set_xlim(0,max(1,max(v))*1.2)
        ax.invert_yaxis(); ax.set_xlabel("Crack annotations"); ax.set_title(f"{s}px evaluation")
        old.grid_axis(ax,"x")
    maxx=max(ax.get_xlim()[1] for ax in axs[0])
    for ax in axs[0]: ax.set_xlim(0,maxx)
    save(fig,out,"three_model_crack_match_patterns")


def plot_errors(errors,out):
    fig,axs=figure("Error type comparison at confidence 0.25",
        "Paired classification/localization errors contribute to both FP and FN. "
        "Extra and unmatched predictions contribute to FP; missed GT contributes to FN.",figsize=(15,8))
    labels=["Classification","Localization","Class + location","Extra overlapping","Unmatched prediction","Missed GT"]
    x=np.arange(6); w=.25
    for j,s in enumerate(SIZES):
        ax=axs[0,j]
        for i,m in enumerate(MODELS):
            b=ax.barh(x+(i-1)*w,[errors[m,s,FIXED,e] for e in old.ERRORS],w*.92,
                      color=COLORS[i],label=m)
            ax.bar_label(b,fmt="%.0f",padding=3,fontsize=8)
        ax.set_yticks(x,labels,fontsize=9); ax.invert_yaxis(); ax.set_xlim(0,ax.get_xlim()[1]*1.2)
        ax.set_title(f"{s}px evaluation"); ax.set_xlabel("Error events"); old.grid_axis(ax,"x")
    maxx=max(ax.get_xlim()[1] for ax in axs[0])
    for ax in axs[0]: ax.set_xlim(0,maxx)
    fig.subplots_adjust(left=.17,wspace=.38)
    legend(fig,axs[0,0]); save(fig,out,"fixed_threshold_error_types")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,default=audit.OUTPUT,help="Full Day 31 report directory, not smoke output")
    p.add_argument("--day26-dir",type=Path,help="Override saved historical Day 26 report path")
    p.add_argument("--dry-run",action="store_true",help="Validate reports only; do not create charts")
    args=p.parse_args()
    print("===== AUTOINSPECT AI - DAY 31 STATISTICAL VISUALIZATION =====")
    run=args.run_dir.resolve()
    data=load_reports(run,args.day26_dir.resolve() if args.day26_dir else None)
    oi,ci,errors,best,best_crack,geom,paired,patterns=data
    print("Verified: 72 overall, 432 per-class, 504 error, 52,320 GT detail, "
          "1,200 size, 120 crack geometry, 120 paired, 5,310 crack transition, "
          "320 match-pattern and 132 effect rows.")
    print("Historical Day 26 reproducibility: 1680/1680 count checks matched.")
    for label,rows in (("Pooled F1",best),("Crack F1",best_crack)):
        r=max(rows.values(),key=audit.previous.rank)
        print(f"Best tested {label}: {r['model']} / {r['evaluation_resolution']}px | "
              f"conf {r['threshold']:.2f} | F1 {r['f1_percent']:.2f}%")
    if args.dry_run:
        print("Dry run completed successfully! No charts created.")
        return
    out=run/"charts"
    if out.exists():
        out=run/f"charts_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(exist_ok=False)
    setup()
    plot_pooled(oi,out)
    plot_best(best,best_crack,out)
    plot_weak(oi,ci,out)
    plot_geometry(geom,out)
    plot_transitions(paired,patterns,out)
    plot_errors(errors,out)
    print(f"Charts generated: {len(list(out.glob('*.png')))}")
    print(f"Charts saved to: {out}")
    print("Day 31 visualization completed successfully. No source reports, labels or weights changed.")


if __name__=="__main__":
    main()
