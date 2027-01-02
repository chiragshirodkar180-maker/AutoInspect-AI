"""AutoInspect AI — Day 33: statistical visualization of the localization audit.

Revalidate the full Day 32 reports, reconstruct all eight Day 33 tables,
check file identity and row agreement, and render twelve charts.
No training, model inference, label/weight modifications, threshold
optimization or reserved TEST evaluation. --dry-run writes no files.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import analyze_weak_class_localization as audit

P = audit.POLICIES
FOCUS = audit.FOCUS
WEAK = ("dent", "scratch", "crack")
EVENTS = audit.GT_EVENTS
E_NAMES = ("Correct match", "Classification", "Localization", "Class + location", "Missed GT")
E_SHORT = ("Correct", "Class", "Loc", "Both", "Miss")
E_COLORS = ("#139693", "#db9959", "#5a83ac", "#8974ac", "#c7d0d9")
P_NAMES = ("Fixed 0.25", "Best global", "Crack override", "Classwise F1", "Pooled optimal")
P_COLORS = ("#9eafbd", "#4a7198", "#ce8e4c", "#8674a9", "#139693")
P_MARKERS = ("o", "s", "^", "D", "P")
G_NAMES = ("Small + thin", "Small only", "Thin only", "Neither")
INK, MUTED = "#173149", "#627487"
CASE_NAMES = [f"D{m.split()[-1]}\n{s}px" for m, s in audit.CASES]
EXPECTED = dict(zip(
    ("class_failure_breakdown.csv", "weak_geometry_failure_breakdown.csv",
     "assigned_pair_overlap_summary.csv", "assigned_gt_prediction_matrix.csv",
     "policy_fp_recall_tradeoff.csv", "weak_failure_event_transitions.csv",
     "weak_object_policy_patterns.csv", "weak_policy_pattern_summary.csv"),
    (240, 480, 960, 1260, 30, 2400, 8436, 120),
))
require = audit.require


def key(r):
    return r["model"], int(r["evaluation_resolution"]), r["policy"]


def indexed(rows, getkey):
    result = {}
    for r in rows:
        k = getkey(r)
        require(k not in result, f"Duplicate chart row: {k}")
        result[k] = r
    return result


def snapshots_unchanged(snapshots):
    require(all(audit.digest(path) == expected for path, expected in snapshots.items()),
            "A source report changed. Abort visualization.")


def check_csv(path, expected):
    """Strictly compare every row and field against the regenerated report."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == list(expected[0]), f"Column mismatch: {path.name}")
        count = 0
        for count, actual in enumerate(reader, start=1):
            require(count <= len(expected), f"Extra rows: {path.name}")
            desired = {k: ("" if v is None else str(v)) for k, v in expected[count-1].items()}
            require(actual == desired, f"Report mismatch: {path.name}, data row {count}")
    require(count == len(expected), f"Missing rows: {path.name}")


def validate(run):
    import visualize_class_specific_confidence as prior
    meta_path = run / "experiment_settings.json"
    snapshots = {meta_path: audit.digest(meta_path)}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    required = dict(day=33, stage="report_only_weak_class_localization",
                    dataset_split="validation", original_validation_images=810,
                    original_validation_annotations=1744, weak_annotation_count=1406,
                    policies=list(P), model_resolution_cases=[list(c) for c in audit.CASES],
                    match_iou=.50, lower_diagnostic_iou=.10, geometry_projection=480,
                    small_area_threshold=1024, thin_short_side_threshold=16,
                    ground_truth_events=list(EVENTS), source_event_order=list(prior.EVENTS),
                    source_count_checks={"planned":1050,"historical_global":84,"differences":0},
                    new_inference_calls=0, training_performed=False,
                    test_evaluated=False, independent_test_result=False, thresholds_changed=False,
                    report_rows=EXPECTED)
    for name, value in required.items():
        require(meta.get(name) == value, f"Unexpected Day 33 setting: {name}")
    require(set(meta["report_sha256"]) == set(EXPECTED), "Unexpected Day 33 report hash names.")
    for name, h in meta["report_sha256"].items():
        snapshots[run/name] = h
    source_run = Path(meta["source_verification_dir"]).resolve()
    plan = Path(meta["source_plan_dir"]).resolve()
    day31 = Path(meta["source_day31_dir"]).resolve()
    day26 = Path(meta["source_day26_dir"]).resolve()
    expected_sources = ({source_run / f for f in prior.REPORTS}
                        | {plan / f for f in prior.direct.PLAN_FILES}
                        | {day31 / f for f in prior.planner.SOURCE_FILES})
    saved_sources = {Path(p).resolve(): h for p,h in meta["source_sha256"].items()}
    require(set(saved_sources) == expected_sources, "Day 33 source report manifest differs.")
    snapshots.update(saved_sources)
    snapshots_unchanged(snapshots)
    old = prior.audit.read_json(source_run / "experiment_settings.json")
    for field in ("checkpoint_sha256", "validation_manifest_sha256", "validation_label_sha256"):
        require(meta[field] == old[field], f"Archived source identity differs: {field}")
    source = prior.verify_sources(source_run, old, plan, day31, day26)
    data = prior.validate_direct(source_run, old, source)
    records, objects = audit.read_details(source_run, data, tuple(prior.EVENTS))
    reports = audit.analyze(records, objects, data)
    require({name: len(rows) for name, rows in reports.items()} == EXPECTED,
            "Unexpected regenerated report sizes.")
    for name, rows in reports.items():
        check_csv(run/name, rows)
    snapshots_unchanged(snapshots)
    return reports, snapshots


def charts_data(r):
    return SimpleNamespace(
        F=indexed(r["class_failure_breakdown.csv"],lambda x:(*key(x),x["class_group"])),
        G=indexed(r["weak_geometry_failure_breakdown.csv"],lambda x:(*key(x),x["class_group"],x["geometry_stratum"])),
        A=indexed(r["assigned_pair_overlap_summary.csv"],lambda x:(*key(x),x["class_group"],x["event"])),
        C=indexed(r["assigned_gt_prediction_matrix.csv"],lambda x:(*key(x),x["gt_class"],x["assigned_prediction_class"])),
        T=indexed(r["policy_fp_recall_tradeoff.csv"],key),
        E=indexed(r["weak_failure_event_transitions.csv"],lambda x:(*key(x),x["class_group"],x["baseline_event"],x["candidate_event"])),
        S=indexed(r["weak_policy_pattern_summary.csv"],lambda x:(x["model"],int(x["evaluation_resolution"]),x["class_group"],x["geometry_stratum"])),
    )


def setup():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
        "axes.labelcolor":INK, "axes.edgecolor":"#a8b7c5", "text.color":INK,
        "xtick.color":INK, "ytick.color":INK, "axes.spines.top":False,
        "axes.spines.right":False, "savefig.facecolor":"white"})


def figure(title, note, rows=1, cols=1, size=(12,6.7), top=.78, bottom=.18, left=.10, right=.95, hspace=.40, wspace=.30):
    fig, axs = plt.subplots(rows, cols, figsize=size, squeeze=False)
    fig.suptitle("AutoInspect AI - " + title, x=.055,y=.975,ha="left",fontsize=22,weight="bold")
    fig.text(.055,.90,"Day 33 | 810 validation images, 1,744 annotations | Match IoU 0.50",
             fontsize=11,color=MUTED)
    import textwrap
    wrapped = textwrap.fill(note, width=max(88, int(size[0]*12)))
    fig.text(.055,.025,wrapped,fontsize=9.5,color=MUTED,va="bottom")
    fig.subplots_adjust(left=left,right=right,top=top,bottom=bottom,hspace=hspace,wspace=wspace)
    return fig, axs


def save(fig, out, name):
    fig.savefig(out/(name+".png"),dpi=180,facecolor="white",bbox_inches="tight",pad_inches=.16)
    plt.close(fig)
    print("Saved:", name+".png")


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color="#dce4e9",linewidth=.8)


def legend(fig, ax, ncol=5):
    h,l=ax.get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",bbox_to_anchor=(.52,.86),ncol=ncol,frameon=False,fontsize=9.5)


def stack(ax, matrix, labels, colors, xticks, ylabel, percent=False, label_counts=False, rotation=None):
    x=np.arange(len(xticks))
    bottom=np.zeros(len(xticks))
    for i, (label,color) in enumerate(zip(labels,colors)):
        vals=np.asarray(matrix[i],dtype=float)
        ax.bar(x,vals,bottom=bottom,color=color,label=label,width=.72)
        if label_counts:
            threshold=5 if percent else max(float(np.max(np.sum(matrix,axis=0)))*.045, 1)
            for j,v in enumerate(vals):
                if v>=threshold:
                    ax.text(j,bottom[j]+v/2,f"{v:.0f}"+("%" if percent else ""),ha="center",va="center",
                            fontsize=9,color="white" if i<len(colors)-1 else INK,weight="bold")
        bottom+=vals
    rotation = (22 if len(xticks)>4 else 0) if rotation is None else rotation
    ax.set_xticks(x,xticks,rotation=rotation,ha="right" if rotation else "center")
    ax.set_ylabel(ylabel)
    if percent: ax.set_ylim(0,100)
    else:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(0,max(bottom)*1.04 if max(bottom)>0 else 1)
    grid(ax)


def heat(ax, values, labels, xs, ys, cmap="Blues", vmin=0, vmax=None, xrotation=0):
    v=np.asarray(values,dtype=float)
    masked=np.ma.masked_invalid(v)
    palette=plt.get_cmap(cmap).copy(); palette.set_bad("#e2e8ef")
    im=ax.imshow(masked,aspect="auto",cmap=palette,vmin=vmin,vmax=vmax)
    ax.set_xticks(range(len(xs)),xs,rotation=xrotation,ha="right" if xrotation else "center",fontsize=9)
    ax.set_yticks(range(len(ys)),ys,fontsize=10)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            color="white" if np.isfinite(v[i,j]) and im.norm(v[i,j])>.63 else INK
            ax.text(j,i,labels[i][j],ha="center",va="center",fontsize=9,color=color,weight="bold")
    return im


def plot_partition(d,out):
    fig, axs=figure("Weak-class failure partition | Day 30 / 480px",
        "Each stack partitions the original annotations exactly once. Classification/location diagnostic pairings are not additional true positives.",
        cols=3,size=(16,7.3),top=.76,bottom=.25,wspace=.32)
    for ax,c in zip(axs[0],WEAK):
        rows=[d.F[*FOCUS,p,c] for p in P]
        matrix=[[r["true_positives" if e==audit.TP else e] for r in rows] for e in EVENTS]
        stack(ax,matrix,E_NAMES,E_COLORS,P_NAMES,"GT objects",label_counts=True)
        ax.set_title(f"{c.title()} | n={rows[0]['ground_truth']}",weight="bold")
    legend(fig,axs[0,0])
    save(fig,out,"day30_480_weak_failure_partition")


def plot_fn_composition(d,out):
    fig,axs=figure("Composition of weak-class false negatives",
        "Denominator: false negatives, not all annotations. Compare the same classwise-F1 policy across checkpoints and sizes; paired errors and missed GT are exclusive.",
        cols=3,size=(16,7),top=.76,bottom=.26,wspace=.34)
    for ax,c in zip(axs[0],WEAK):
        rows=[d.F[m,s,"classwise_f1",c] for m,s in audit.CASES]
        matrix=[[100*r[e]/r["false_negatives"] if r["false_negatives"] else 0 for r in rows] for e in EVENTS[1:]]
        labels=[f"{case}\nFN {r['false_negatives']}" for case,r in zip(CASE_NAMES,rows)]
        stack(ax,matrix,E_NAMES[1:],E_COLORS[1:],labels,"Share of FN (%)",percent=True,rotation=0)
        ax.tick_params(axis="x",labelsize=9)
        ax.set_title(c.title(),weight="bold")
    legend(fig,axs[0,0],4)
    save(fig,out,"weak_false_negative_composition")


def plot_geometry(d,out):
    fig,axs=figure("Weak-class recall by projected geometry | Day 30 / 480px",
        "Labels: matched / ground truth. Gray cells with n=0 are undefined, not zero recall. Geometry uses nominal 480px projection: small area <1,024 px², thin shorter side <16px.",
        cols=3,size=(17,6.8),top=.77,bottom=.22,left=.08,right=.96,wspace=.38)
    for ax,c in zip(axs[0],WEAK):
        rows=[[d.G[*FOCUS,p,c,g] for g in audit.GEOMETRY] for p in P]
        values=[[r["recall_percent"] if r["ground_truth"] else np.nan for r in row] for row in rows]
        labels=[[f"{r['true_positives']}/{r['ground_truth']}" if r["ground_truth"] else "n=0" for r in row] for row in rows]
        im=heat(ax,values,labels,G_NAMES,P_NAMES,cmap="YlGnBu",vmax=100,xrotation=30)
        ax.set_title(c.title(),weight="bold")
    fig.colorbar(im,ax=list(axs[0]),location="right",fraction=.025,pad=.02,label="Recall (%)")
    save(fig,out,"day30_480_weak_geometry_recall")


def plot_persistent_geometry(d,out):
    fig,axs=figure("Persistent weak-class failures by geometry | Day 30 / 480px",
        "Never matched means no correct assignment under any of the five tested policies; missed every policy is the narrower event of unpaired GT every time. These are not independent trials.",
        cols=2,size=(13,6.6),top=.77,bottom=.22,left=.11,wspace=.34)
    for ax,field,title in zip(axs[0],("never_matched","missed_by_every_policy"),("Never correctly matched","Missed GT in every policy")):
        rows=[[d.S[*FOCUS,c,g] for g in audit.GEOMETRY] for c in WEAK]
        v=[[100*r[field]/r["ground_truth"] if r["ground_truth"] else np.nan for r in row] for row in rows]
        lab=[[f"{r[field]}/{r['ground_truth']}" if r["ground_truth"] else "n=0" for r in row] for row in rows]
        im=heat(ax,v,lab,G_NAMES,[c.title() for c in WEAK],cmap="Oranges",vmax=100,xrotation=25)
        ax.set_title(title,weight="bold")
    fig.colorbar(im,ax=list(axs[0]),location="right",fraction=.03,pad=.03,label="Share of ground truth (%)")
    save(fig,out,"day30_480_persistent_geometry")


def plot_overlap(d,out):
    fig,axs=figure("Assigned-pair overlap distribution | Day 30 / 480px",
        "Classwise F1 policy. Only assigned GT pair events appear. These stored overlaps are not best proposal IoUs, a different matching threshold test or an estimate of recoverable detections.",
        cols=3,size=(15.5,7),top=.76,bottom=.22,wspace=.33)
    fields=("overlap_lt_025","overlap_025_to_lt_050","overlap_050_to_lt_075","overlap_075_to_100")
    labels=("<0.25","0.25–<0.50","0.50–<0.75","0.75–1.00")
    for ax,c in zip(axs[0],WEAK):
        rr=[d.A[*FOCUS,"classwise_f1",c,e] for e in audit.PAIRED]
        values=[[r[f] for r in rr] for f in fields]
        stack(ax,values,labels,("#d99a60","#9276ad","#6792b4","#139693"),E_SHORT[:-1],"Assigned pairs",label_counts=True)
        ax.set_title(c.title(),weight="bold")
        for j,r in enumerate(rr):
            if r["paired_count"]:
                ax.text(j,r["paired_count"]+max(1,max(q["paired_count"] for q in rr)*.012),
                        f"n={r['paired_count']}",ha="center",fontsize=9,clip_on=False)
    legend(fig,axs[0,0],4)
    save(fig,out,"day30_480_assigned_pair_overlap")


def plot_class_matrix(d,out):
    fig,axs=figure("Assigned GT-to-prediction class matrix | Day 30 / 480px",
        "Counts (color = percentage of actual GT class). The diagonal includes same-class localization errors; it is not a TP count. Unpaired GT has no assigned prediction. Prediction-only FP are excluded.",
        cols=2,size=(16,7.4),top=.78,bottom=.25,left=.10,right=.96,wspace=.32)
    pred=(*audit.NAMES,"unpaired_ground_truth")
    for ax,p in zip(axs[0],("classwise_f1","pooled_f1_optimal")):
        rows=[[d.C[*FOCUS,p,c,q] for q in pred] for c in audit.NAMES]
        v=[[r["percent_of_gt_class"] for r in row] for row in rows]
        lab=[[str(r["count"]) for r in row] for row in rows]
        im=heat(ax,v,lab,[q.title() if q!="unpaired_ground_truth" else "Unpaired GT" for q in pred],
                [c.title() for c in audit.NAMES],vmax=100,xrotation=35)
        ax.set_title(P_NAMES[P.index(p)],weight="bold")
        ax.set_xlabel("Assigned predicted class"); ax.set_ylabel("Ground-truth class")
    fig.colorbar(im,ax=list(axs[0]),location="right",fraction=.025,pad=.03,label="% of GT class")
    save(fig,out,"day30_480_assigned_class_matrix")


def plot_crack_tradeoff(d,out):
    fig,axs=figure("Crack false-positive / recall trade-off | Day 30 / 480px",
        "Equal coordinates are grouped: fixed and best global coincide; crack override and classwise coincide. Nondominance only compares the five verified policies, not other thresholds or models.",
        size=(13,6.8),top=.79,bottom=.17,left=.10,right=.60)
    ax=axs[0,0]
    grouped={}
    for i,p in enumerate(P):
        r=d.T[*FOCUS,p]; coords=(r["crack_false_positives"],r["crack_recall_percent"])
        grouped.setdefault(coords,[]).append((i,r))
    entries=sorted(grouped.items())
    for i,((fp,rec),items) in enumerate(entries):
        idx,row=items[-1]
        ax.scatter(fp,rec,s=180,color=P_COLORS[idx],edgecolor="white",linewidth=1.5,zorder=3)
        ax.text(fp,rec,str(i+1),ha="center",va="center",fontsize=9,color="white",weight="bold",zorder=4)
        label=" / ".join(P_NAMES[j] for j,_ in items)
        y=.76-i*(.54/max(len(entries)-1,1))
        fig.text(.65,y,f"{i+1}   {label}",fontsize=11,color=P_COLORS[idx],weight="bold")
        fig.text(.65,y-.035,f"conf {row['crack_threshold']:.2f} | {row['crack_true_positives']}/177 TP | {fp} FP",
                 fontsize=10,color=INK)
        fig.text(.65,y-.059,f"Recall {rec:.2f}% | F1 {row['crack_f1_percent']:.2f}%",fontsize=10,color=MUTED)
    xs=[x for x,_ in grouped]; ys=[y for _,y in grouped]
    ax.set_xlim(-max(1,max(xs)*.04),max(xs)*1.12+1); ax.set_ylim(0,max(ys)*1.25+1)
    ax.set_xlabel("Crack false positives (count)"); ax.set_ylabel("Crack recall (%)"); grid(ax,"both")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig,out,"day30_480_crack_fp_recall_tradeoff")


def plot_pooled_tradeoff(d,out):
    fig,axs=figure("Pooled correct matches versus false positives",
        "Each panel compares five verified policies on the same 1,744 GT objects. Hollow markers indicate dominated points within that panel. Overlapping policies can have identical counts.",
        rows=2,cols=3,size=(15.5,9.0),top=.76,bottom=.13,wspace=.30,hspace=.42)
    xs=[r["false_positives"] for r in d.T.values()]; ys=[r["true_positives"] for r in d.T.values()]
    xlim=(0,max(xs)*1.05+1); ylim=(0,max(ys)*1.06+1)
    for ax,(m,s) in zip(axs.flat,audit.CASES):
        for i,p in enumerate(P):
            r=d.T[m,s,p]
            ax.scatter(r["false_positives"],r["true_positives"],s=86,marker=P_MARKERS[i],
                       facecolors=P_COLORS[i] if r["pooled_tp_fp_nondominated"] else "none",
                       edgecolors=P_COLORS[i],linewidth=1.6,label=P_NAMES[i])
        ax.set_title(f"{m} / {s}px",weight="bold")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_xlabel("False positives"); ax.set_ylabel("Correct matches")
        grid(ax,"both")
    legend(fig,axs[0,0])
    save(fig,out,"pooled_tp_fp_tradeoff")


def plot_patterns(d,out):
    fig,axs=figure("Persistent weak-class policy patterns",
        "Each annotation belongs to one mutually exclusive group per checkpoint/resolution. No aggregation across resolutions or checkpoints; the five policies reuse the same validation images.",
        cols=3,size=(16,7),top=.76,bottom=.26,wspace=.33)
    fields=("all_matched","some_matched","never_matched"); labels=("Matched by all","Matched by some","Never matched")
    for ax,c in zip(axs[0],WEAK):
        r=[d.S[m,s,c,"all_geometry"] for m,s in audit.CASES]
        vals=[[100*q[f]/q["ground_truth"] for q in r] for f in fields]
        stack(ax,vals,labels,("#139693","#e0b56d","#c7d0d9"),CASE_NAMES,"Share of GT (%)",percent=True,label_counts=True,rotation=0)
        ax.set_title(c.title(),weight="bold")
    legend(fig,axs[0,0],3)
    save(fig,out,"persistent_weak_policy_patterns")


def plot_transitions(d,out,group,name):
    fig,axs=figure(f"{group.title()} event transitions | Day 30 / 480px",
        "Each cell counts the same GT objects with a baseline event (row) and candidate event (column). Baseline is best global F1; correct matches require same-class IoU ≥0.50.",
        cols=3,size=(16,6.7),top=.77,bottom=.20,left=.075,right=.96,wspace=.35)
    policies=("crack_override","classwise_f1","pooled_f1_optimal")
    n=d.F[*FOCUS,"best_global_f1",group]["ground_truth"]
    for ax,p in zip(axs[0],policies):
        rows=[[d.E[*FOCUS,p,group,e1,e2]["count"] for e2 in EVENTS] for e1 in EVENTS]
        im=heat(ax,rows,[[str(v) for v in row] for row in rows],E_SHORT,E_SHORT,cmap="Blues",vmax=n,xrotation=25)
        ax.set_title(P_NAMES[P.index(p)],weight="bold")
        ax.set_xlabel("Candidate event"); ax.set_ylabel("Baseline event")
    fig.colorbar(im,ax=list(axs[0]),location="right",fraction=.025,pad=.025,label="GT count")
    save(fig,out,name)


def plot_summary(d,out):
    fig,axs=figure("Persistent missed objects versus never matched | Day 30 / 480px",
        "Never matched includes paired errors and unpaired misses. Missed in every policy is a subset, not a separate additive category. Counts are based on the same unique annotations.",
        size=(11.5,6.8),top=.76,bottom=.18)
    ax=axs[0,0]; groups=(*WEAK,"weak classes"); x=np.arange(len(groups))
    rr=[d.S[*FOCUS,c,"all_geometry"] for c in groups]
    for offset,field,label,color in ((-.19,"never_matched","Never correctly matched","#bf7852"),
                                     (.19,"missed_by_every_policy","Missed GT in all five","#597f9f")):
        vals=[100*r[field]/r["ground_truth"] for r in rr]
        bars=ax.bar(x+offset,vals,.36,label=label,color=color)
        for bar,r in zip(bars,rr):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1.3,
                    f"{r[field]}/{r['ground_truth']}",ha="center",fontsize=9)
    ax.set_xticks(x,[c.title() for c in groups]); ax.set_ylim(0,108); ax.set_ylabel("Share of ground truth (%)")
    grid(ax);legend(fig,ax,2)
    save(fig,out,"day30_480_persistent_weak_summary")


def render(reports,out):
    setup();d=charts_data(reports)
    plot_partition(d,out)
    plot_fn_composition(d,out)
    plot_geometry(d,out)
    plot_persistent_geometry(d,out)
    plot_overlap(d,out)
    plot_class_matrix(d,out)
    plot_crack_tradeoff(d,out)
    plot_pooled_tradeoff(d,out)
    plot_patterns(d,out)
    plot_transitions(d,out,"crack","day30_480_crack_event_transitions")
    plot_transitions(d,out,"weak classes","day30_480_weak_event_transitions")
    plot_summary(d,out)
    require(len(list(out.glob("*.png")))==12,"Expected exactly twelve charts.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    default=Path(__file__).resolve().parents[1]/"data"/"processed"/"evaluation"/"day33_weak_class_localization"
    parser.add_argument("--run-dir",type=Path,default=default,
                        help="Full Day 33 audit report directory (select timestamped run if needed)")
    parser.add_argument("--dry-run",action="store_true",help="Validate reports, write no charts")
    args=parser.parse_args()
    run=args.run_dir.resolve()
    print("===== AUTOINSPECT AI - DAY 33 STATISTICAL VISUALIZATION =====")
    reports,snapshots=validate(run)
    print("Source Day 32 report identity, exact certificates and 1,134 count checks verified.")
    print("All eight Day 33 report SHA256 hashes and every reconstructed CSV row matched.")
    print(f"Verified {sum(EXPECTED.values()):,} report rows across {len(EXPECTED)} CSVs.")
    for filename,n in EXPECTED.items(): print(f"{filename}: {n:,}")
    d=charts_data(reports)
    print("\n===== DAY 30 / 480PX PERSISTENT WEAK-CLASS FAILURES =====")
    for c in (*WEAK,"weak classes"):
        r=d.S[*FOCUS,c,"all_geometry"]
        print(f"{c}: never matched {r['never_matched']}/{r['ground_truth']} "
              f"({r['never_matched_percent']:.2f}%) | missed in all five {r['missed_by_every_policy']}")
    if args.dry_run:
        print("Dry run completed successfully! No charts created.")
        return
    out=run/"charts"
    if out.exists(): out=run/f"charts_{datetime.now():%Y%m%d_%H%M%S_%f}"
    with TemporaryDirectory(prefix=".day33_charts_",dir=run) as tmp:
        stage=Path(tmp)/"charts";stage.mkdir()
        render(reports,stage)
        snapshots_unchanged(snapshots)
        require(not out.exists(),f"Chart output already exists: {out}")
        stage.rename(out)
    print("Charts generated: 12")
    print(f"Charts saved to: {out}")
    print("Day 33 visualization completed successfully. No inference, training, labels or weights changed.")


if __name__=="__main__":
    main()
