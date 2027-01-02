"""AutoInspect AI — Day 34: report-only visualization of 480px vs 640px.

Verify historical sources, all 18 CSV hashes, count accounting and derived
tables before drawing charts. The original 480px threshold vectors are held
fixed. No inference, training, policy optimization or reserved TEST access.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import compare_higher_resolution_inference as audit
import visualize_weak_class_localization as prior

M, S, P = audit.MODELS, audit.SIZES, audit.POLICIES
N, G, E = audit.NAMES, audit.STRATA, audit.GT_EVENTS
W = ("dent", "scratch", "crack", "weak classes")
PN = ("Fixed 0.25", "Best global", "Crack override", "Classwise F1", "Pooled optimal")
GN = ("Small + thin", "Small only", "Thin only", "Neither")
EN = ("Correct", "Class", "Loc", "Both", "Miss")
COL = ("#527c9f", "#139693")
INK, MUTED = "#173149", "#627487"
EXPECTED = dict(zip((
    "resolution_effect.csv", "per_class_resolution_effect.csv",
    "resolution_error_effect.csv", "weak_geometry_failure_breakdown.csv",
    "paired_resolution_summary.csv", "paired_geometry_summary.csv",
    "weak_resolution_event_transitions.csv", "crack_resolution_transitions.csv",
    "weak_persistent_resolution_patterns.csv", "weak_persistent_resolution_summary.csv",
    "prediction_timing_summary.csv", "policy_comparison.csv",
    "per_class_policy_comparison.csv", "policy_error_types.csv",
    "ground_truth_resolution_details.csv", "image_prediction_timings.csv",
    "baseline_count_check.csv", "baseline_gt_event_check.csv"),
    (15,90,105,480,120,240,1500,2655,4218,60,6,30,180,210,52320,4860,630,15)))
RAW = dict(overall="policy_comparison.csv", classes="per_class_policy_comparison.csv",
           errors="policy_error_types.csv", details="ground_truth_resolution_details.csv",
           timings="image_prediction_timings.csv")
ROOT = Path(__file__).resolve().parents[1]
require = audit.require


def validate(run):
    import verify_class_specific_confidence as direct
    meta_path = run / "experiment_settings.json"
    meta = audit.read_json(meta_path)
    mandatory = dict(day=34, stage="locked_480_policy_resolution_comparison",
        dataset_split="validation", smoke_test=False, training_performed=False,
        test_evaluated=False, independent_test_result=False, thresholds_changed=False,
        threshold_reoptimization=False, models=list(M), evaluation_resolutions=list(S),
        policy_source_resolution=480, policies=list(P), original_validation_images=810,
        original_validation_annotations=1744, evaluated_images=810,
        evaluated_annotations=1744, evaluated_class_counts=dict(zip(N,audit.COUNTS)),
        inference_confidence=.01, match_iou=.50, lower_iou=.10, nms_iou=.70,
        max_det=300, device="cpu", geometry_projection=480, small_area_threshold=1024,
        thin_short_side_threshold=16, inference_calls=4860,
        baseline_count_check=dict(status="match",checks=630,differences=0),
        baseline_gt_event_check=dict(status="match",checks=26160,differences=0),
        protected_input_files_unchanged=True,label_hashes_unchanged=True,
        report_rows=EXPECTED)
    for k,v in mandatory.items():
        require(meta.get(k)==v, f"Unexpected Day 34 setting: {k}")
    require(set(meta["report_sha256"])==set(EXPECTED), "Day 34 CSV manifest differs")
    snapshots = {meta_path:audit.digest(meta_path)}
    snapshots.update({run/n:h for n,h in meta["report_sha256"].items()})
    prior.snapshots_unchanged(snapshots)
    run33=Path(meta["source_day33_dir"]).resolve()
    run32=Path(meta["source_day32_dir"]).resolve()
    _, sources=prior.validate(run33)
    require({Path(p).resolve():h for p,h in meta["source_sha256"].items()}==
            {p.resolve():h for p,h in sources.items()}, "Day 34 historical manifest differs")
    snapshots.update(sources)
    old33=audit.read_json(run33/"experiment_settings.json")
    old32=audit.read_json(run32/"experiment_settings.json")
    require(Path(old33["source_verification_dir"]).resolve()==run32,
            "Historical Day 32 directory differs")
    for k in ("checkpoint_sha256","validation_manifest_sha256","validation_label_sha256"):
        require(meta[k]==old33[k]==old32[k],f"Historical identity differs: {k}")
    archived=audit.index(old32["policy_thresholds"],audit.key)
    vectors=audit.index(meta["policy_thresholds"],lambda r:(r["model"],r["policy"]))
    require(set(vectors)=={(m,p) for m in M for p in P},"Wrong locked policy keys")
    locked={}
    for m in M:
        for p in P:
            v=vectors[m,p]["thresholds"]
            require(v==archived[m,480,p]["thresholds"],"Locked thresholds changed")
            locked[m,p]=tuple(v[n] for n in N)
    distinct={m:len({locked[m,p] for p in P}) for m in M}
    require(meta["rematch_calls"]==810*2*sum(distinct.values()),"Rematch total differs")
    cases=audit.index(meta["cases"],lambda r:(r["model"],int(r["evaluation_resolution"])))
    require(set(cases)=={(m,s) for m in M for s in S},"Case identities differ")
    for (m,s),r in cases.items():
        require(r["images_analyzed"]==810 and r["ground_truth_annotations"]==1744
                and r["class_counts"]==dict(zip(N,audit.COUNTS))
                and r["distinct_policies"]==distinct[m]
                and r["inference_calls"]==810 and r["rematch_calls"]==810*distinct[m],
                "Case accounting differs")
    rows={n:audit.read_csv(run/n) for n in EXPECTED}
    require({n:len(r) for n,r in rows.items()}==EXPECTED,"Report row totals differ")
    raw={k:rows[n] for k,n in RAW.items()}
    names=meta["evaluated_image_names"]
    require(len(names)==len(set(names))==810,"Invalid image manifest")
    for m in M:
        for s in S:
            ordered=sorted((r for r in raw["timings"] if r["model"]==m
                            and int(r["evaluation_resolution"])==s),key=lambda r:int(r["call_index"]))
            require([r["image"] for r in ordered]==names,"Timing image order differs")
    name_set=set(names)
    require(all(r["image"] in name_set for r in raw["details"]),"Unexpected GT image")
    # Rebuild metrics from integer TP/FP/GT using the original exact Day 32 formulas.
    O=audit.index(raw["overall"],audit.key)
    C=audit.index(raw["classes"],lambda r:(*audit.key(r),int(r["class_id"])))
    for m in M:
        for s in S:
            for p in P:
                opts=[]
                for c in range(6):
                    r=C[m,s,p,c]
                    opts.append(direct.planner.Option(locked[m,p][c],
                        int(r["ground_truth"]),int(r["true_positives"]),int(r["false_positives"])))
                a,b=direct.policy_rows(dict(model=m,evaluation_resolution=s),p,tuple(opts))
                for original, expected in [(O[m,s,p],a)]+[(C[m,s,p,c],b[c]) for c in range(6)]:
                    require(original=={k:str(v) for k,v in expected.items()},"Metric reconstruction mismatch")
    rebuilt=audit.summarize(raw,locked)
    old={k:[r for r in audit.read_csv(run32/n) if int(r["evaluation_resolution"])==480]
         for k,n in dict(overall=RAW["overall"],classes=RAW["classes"],errors=RAW["errors"],
                         details="ground_truth_policy_details.csv").items()}
    base={k:[r for r in raw[k] if int(r["evaluation_resolution"])==480] for k in old}
    checks,events=audit.compare_baseline(base,old,False)
    require(all(r["match"]==1 for r in checks) and sum(r["matched"] for r in events)==26160,
            "Historical 480px baseline differs")
    rebuilt.update({"baseline_count_check.csv":checks,"baseline_gt_event_check.csv":events})
    for n,r in rebuilt.items():
        prior.check_csv(run/n,r)
    historic=audit.index(audit.read_csv(run33/"weak_policy_pattern_summary.csv"),
        lambda r:(r["model"],int(r["evaluation_resolution"]),r["class_group"],r["geometry_stratum"]))
    for r in rebuilt["weak_persistent_resolution_summary.csv"]:
        old=historic[r["model"],480,r["class_group"],r["geometry_stratum"]]
        require(int(old["ground_truth"])==r["ground_truth"] and
                int(old["never_matched"])==r["never_matched_480"] and
                int(old["missed_by_every_policy"])==r["missed_all_480"],
                "Historical persistent failure counts differ")
    prior.snapshots_unchanged(snapshots)
    return rows,snapshots


def figure(title, foot, nrows=1,ncols=1, size=(13,6)):
    fig, axes=plt.subplots(nrows,ncols,figsize=size,squeeze=False)
    fig.patch.set_facecolor("white")
    fig.text(.025,.97,"AutoInspect AI — "+title,fontsize=20,weight="bold",color=INK,va="top")
    fig.text(.025,.92,"Day 34 | 810 validation images, 1,744 unique annotations | Locked 480px policies",
             fontsize=11,color=MUTED,va="top")
    fig.text(.025,.025,foot,fontsize=9,color=MUTED,va="bottom",wrap=True)
    fig.subplots_adjust(left=.09,right=.965,bottom=.17,top=.81,wspace=.28,hspace=.42)
    return fig,axes.flatten()


def style(ax, ylabel=None):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#a4b1bc")
    ax.tick_params(colors=INK,labelsize=9)
    ax.grid(axis="y",alpha=.24)
    ax.set_axisbelow(True)
    if ylabel: ax.set_ylabel(ylabel,color=INK)


def bars(ax, a,b, labels, ylabel, percent=False, annotate=True):
    x=np.arange(len(labels))
    for i,(vals,s) in enumerate(zip((a,b),S)):
        rects=ax.bar(x+(i-.5)*.36,vals,.34,label=f"{s}px",color=COL[i])
        if annotate:
            ax.bar_label(rects,labels=[f"{v:.2f}" if percent else f"{v:,.0f}" for v in vals],
                         fontsize=8,padding=2,color=INK)
    ax.set_xticks(x,labels,rotation=23,ha="right")
    style(ax,ylabel)
    maxv=max([*a,*b,1])
    ax.set_ylim(0,maxv*1.19)
    if not percent: ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def heat(ax, vals, xl, yl, *, cmap="RdBu_r", format_value=lambda x:f"{x:+.2f}", symmetric=True):
    arr=np.asarray(vals,dtype=float)
    if symmetric:
        vmax=max(float(np.nanmax(np.abs(arr))),.001); limits=(-vmax,vmax)
    else: limits=(0,max(float(np.nanmax(arr)),1))
    im=ax.imshow(arr,cmap=cmap,vmin=limits[0],vmax=limits[1],aspect="auto")
    ax.set_xticks(range(len(xl)),xl,rotation=25,ha="right")
    ax.set_yticks(range(len(yl)),yl)
    ax.tick_params(length=0,labelsize=9)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v=arr[i,j]
            if np.isfinite(v):
                rgba=im.cmap(im.norm(v)); bright=.299*rgba[0]+.587*rgba[1]+.114*rgba[2]
                ax.text(j,i,format_value(v),ha="center",va="center",fontsize=9,
                        color="white" if bright<.49 else INK,weight="bold")
    return im


def render(rows,out):
    O=audit.index(rows[RAW["overall"]],audit.key)
    C=audit.index(rows[RAW["classes"]],lambda r:(*audit.key(r),int(r["class_id"])))
    D=audit.index(rows["resolution_effect.csv"],lambda r:(r["model"],r["policy"]))
    Gt=audit.index(rows["weak_geometry_failure_breakdown.csv"],
        lambda r:(*audit.key(r),r["class_group"],r["geometry_stratum"]))
    Pair=audit.index(rows["paired_resolution_summary.csv"],lambda r:(r["model"],r["policy"],r["class_group"]))
    Persist=audit.index(rows["weak_persistent_resolution_summary.csv"],
        lambda r:(r["model"],r["class_group"],r["geometry_stratum"]))
    Errors=audit.index(rows["resolution_error_effect.csv"],
        lambda r:(r["model"],r["policy"],r["error_type"]))
    Trans=audit.index(rows["weak_resolution_event_transitions.csv"],
        lambda r:(r["model"],r["policy"],r["class_group"],r["baseline_event"],r["candidate_event"]))
    Timing=audit.index(rows["prediction_timing_summary.csv"],lambda r:(r["model"],int(r["evaluation_resolution"])))
    names=[]
    def save(fig,name):
        fig.savefig(out/name,dpi=160,bbox_inches="tight",pad_inches=.25,facecolor="white")
        plt.close(fig); names.append(name); print("Saved:",name)

    for field,title,name in (("f1_percent","Pooled F1 by resolution","pooled_f1_resolution.png"),
        ("macro_f1_percent","Macro F1 by resolution","macro_f1_resolution.png"),
        ("crack_f1_percent","Crack F1 by resolution","crack_f1_resolution.png")):
        fig,ax=figure(title,"Same class thresholds at both sizes; this is validation F1 at match IoU 0.50, not AP/mAP.",1,3,(17,6))
        for a,m in zip(ax,M):
            bars(a,[float(O[m,480,p][field]) for p in P],[float(O[m,640,p][field]) for p in P],PN,"F1 (%)",True)
            a.set_title(m,weight="bold",color=INK)
        limit=max(a.get_ylim()[1] for a in ax)
        for a in ax: a.set_ylim(0,limit)
        fig.subplots_adjust(top=.75)
        fig.legend(*ax[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.88),ncol=2,frameon=False)
        save(fig,name)

    fig,ax=figure("Resolution effect on pooled and macro F1","Signed percentage-point changes = 640px minus 480px. Negative values indicate regression.",1,2,(15,6))
    for a,metric,title in zip(ax,("f1_percent","macro_f1_percent"),("Pooled F1","Macro F1")):
        im=heat(a,[[float(D[m,p]["delta_"+metric]) for p in P] for m in M],PN,M,cmap="RdBu")
        a.set_title(title,color=INK,weight="bold")
        fig.colorbar(im,ax=a,fraction=.035,pad=.03,label="Change (pp)")
    save(fig,"f1_resolution_delta.png")

    fig,ax=figure("Detection count changes","Each cell compares the same policy at 640px and 480px. More FP is worse; more TP is better.",1,2,(15,6))
    for a,metric,title,cmap in zip(ax,("true_positives","false_positives"),("TP change","FP change"),("RdBu","RdBu_r")):
        im=heat(a,[[int(D[m,p]["delta_"+metric]) for p in P] for m in M],PN,M,
                cmap=cmap,format_value=lambda x:f"{x:+.0f}")
        a.set_title(title,color=INK,weight="bold")
        fig.colorbar(im,ax=a,fraction=.035,pad=.03,label="Count change")
    save(fig,"tp_fp_resolution_delta.png")

    fig,ax=figure("Day 30 — per-class F1 changes","Change in percentage points (640px minus 480px); class names label actual GT categories.",size=(12,6))
    im=heat(ax[0],[[float(C["Day 30",640,p,c]["f1_percent"])-float(C["Day 30",480,p,c]["f1_percent"])
                   for c in range(6)] for p in P],[n.title() for n in N],PN,cmap="RdBu")
    fig.colorbar(im,ax=ax[0],fraction=.035,pad=.03,label="F1 change (pp)")
    save(fig,"day30_per_class_f1_delta.png")

    fig,ax=figure("Day 30 — crack false positives versus recall","Each point is a locked policy; overlapping policies can share coordinates. Lines connect the same policy across sizes.",size=(12,7))
    a=ax[0]; marks=("o","s","^","D","P")
    for p,label,marker in zip(P,PN,marks):
        r0,r1=(O["Day 30",s,p] for s in S)
        xs=[int(r["crack_false_positives"]) for r in (r0,r1)]
        ys=[float(r["crack_recall_percent"]) for r in (r0,r1)]
        a.plot(xs,ys,color="#91a0ac",lw=1.3,zorder=1)
        for i in range(2): a.scatter(xs[i],ys[i],color=COL[i],marker=marker,s=95,
            edgecolors="white",linewidths=.7,zorder=3)
        a.scatter([],[],color=INK,marker=marker,label=label)
    for i,s in enumerate(S): a.scatter([],[],color=COL[i],label=f"{s}px")
    a.set_xlabel("Crack false positives"); style(a,"Crack recall (%)")
    a.set_xlim(left=0); a.set_ylim(bottom=0)
    a.legend(frameon=False,ncol=2,loc="best",fontsize=9)
    save(fig,"day30_crack_fp_recall.png")

    fig,ax=figure("Day 30 — weak-class recall by geometry","Cells show TP/GT. Strata use the same nominal 480px geometry at both sizes; n=0 means undefined recall.",2,3,(16,8))
    for a,(p,c) in zip(ax,((p,c) for p in (P[3],P[4]) for c in W[:3])):
        records=[[Gt["Day 30",s,p,c,g] for g in G] for s in S]
        arr=np.array([[float(r["recall_percent"]) if r["recall_percent"]!="" else np.nan for r in rr] for rr in records])
        cmap=plt.get_cmap("YlGnBu").copy(); cmap.set_bad("#e3e8ee")
        a.imshow(arr,cmap=cmap,vmin=0,vmax=100,aspect="auto")
        a.set_xticks(range(4),GN,rotation=22,ha="right"); a.set_yticks(range(2),["480px","640px"])
        a.set_title(f"{PN[P.index(p)]} | {c.title()}",color=INK,weight="bold")
        for i,rr in enumerate(records):
            for j,r in enumerate(rr):
                a.text(j,i,f'{r["true_positives"]}/{r["ground_truth"]}' if int(r["ground_truth"]) else "n=0",
                    ha="center",va="center",weight="bold",fontsize=9,color="white" if arr[i,j]>65 else INK)
    fig.subplots_adjust(top=.81,bottom=.15,hspace=.65)
    save(fig,"day30_weak_geometry_recall.png")

    fig,ax=figure("Day 30 — paired detection gains and losses","Same original annotations, same policy; gains are correct only at 640px, losses correct only at 480px.",1,2,(15,6))
    for a,c in zip(ax,("weak classes","crack")):
        y=np.arange(len(P))
        gained=[int(Pair["Day 30",p,c]["640_only"]) for p in P]
        lost=[-int(Pair["Day 30",p,c]["480_only"]) for p in P]
        r=a.barh(y,gained,color=COL[1],label="640 only"); a.bar_label(r,fontsize=9,padding=2)
        r=a.barh(y,lost,color="#c4815c",label="480 only"); a.bar_label(r,labels=[str(-x) for x in lost],fontsize=9,padding=2)
        a.set_yticks(y,PN); a.invert_yaxis(); a.axvline(0,color=INK,lw=.8)
        a.set_title(c.title(),weight="bold",color=INK); a.set_xlabel("Unique GT count (loss ← / gain →)")
        a.set_xlim(min(-1,min(lost))*1.25,max(1,max(gained))*1.25)
    fig.subplots_adjust(left=.15,wspace=.55,top=.75)
    fig.legend(*ax[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.88),ncol=2,frameon=False)
    save(fig,"day30_paired_detection_changes.png")

    fig,ax=figure("Persistent weak-class failures across resolutions","Never matched = not correctly matched by any of the five policies at that size. This is a retrospective union, not an ensemble.",1,3,(17,6))
    for a,m in zip(ax,M):
        def vals(s): return [100*int(Persist[m,c,"all_geometry"][f"never_matched_{s}"])/int(Persist[m,c,"all_geometry"]["ground_truth"]) for c in W]
        bars(a,vals(480),vals(640),[c.title() for c in W],"Never matched (%)",True)
        a.set_title(m,weight="bold",color=INK); a.set_ylim(0,117)
    fig.subplots_adjust(top=.75)
    fig.legend(*ax[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.88),ncol=2,frameon=False)
    save(fig,"persistent_weak_failures.png")

    fig,ax=figure("Day 30 — any-policy coverage gains and losses","Recovered = matched by any tested policy at 640px but none at 480px. Lost = the reverse. This is retrospective diagnostic coverage, not an ensemble.",size=(12,6))
    a=ax[0]; x=np.arange(4)
    lost=[int(Persist["Day 30",c,"all_geometry"]["480_only"]) for c in W]
    gained=[int(Persist["Day 30",c,"all_geometry"]["640_only"]) for c in W]
    for i,(values,label,color) in enumerate(((lost,"Lost (480 only)","#c4815c"),(gained,"Recovered (640 only)",COL[1]))):
        rects=a.bar(x+(i-.5)*.36,values,width=.34,color=color,label=label)
        a.bar_label(rects,fontsize=11,padding=3)
    a.set_xticks(x,[c.title() for c in W]); style(a,"Unique GT annotations")
    a.set_ylim(0,max(1,*lost,*gained)*1.22); a.yaxis.set_major_locator(MaxNLocator(integer=True))
    a.legend(frameon=False,ncol=2,loc="upper left")
    save(fig,"day30_any_policy_coverage.png")

    fig,ax=figure("Day 30 — weak-class event transitions","Rows = event at 480px; columns = event at 640px. Same GT annotations and policy; diagonal = unchanged event.",1,2,(14,6))
    for a,p in zip(ax,(P[3],P[4])):
        vals=[[int(Trans["Day 30",p,"weak classes",before,after]["count"]) for after in E] for before in E]
        im=heat(a,vals,EN,EN,cmap="Blues",format_value=lambda x:f"{x:.0f}",symmetric=False)
        a.set_title(PN[P.index(p)],weight="bold",color=INK); a.set_xlabel("640px event"); a.set_ylabel("480px event")
        fig.colorbar(im,ax=a,fraction=.045,pad=.03,label="GT count")
    save(fig,"day30_weak_event_transitions.png")

    fig,ax=figure("Day 30 — detection error changes","Counts are diagnostic events. Paired class/location errors contribute to both FP and FN. Change = 640px minus 480px.",size=(15,6))
    err=tuple(e for e in audit.EVENTS if e!=audit.TP)
    labels=("Classification","Localization","Class + location","Extra overlap","Unmatched pred.","Missed GT")
    im=heat(ax[0],[[int(Errors["Day 30",p,e]["delta"]) for e in err] for p in P],labels,PN,
            cmap="RdBu_r",format_value=lambda x:f"{x:+.0f}")
    fig.colorbar(im,ax=ax[0],fraction=.035,pad=.03,label="Event count change")
    save(fig,"day30_error_type_delta.png")

    fig,ax=figure("CPU prediction wall time","Sequential predict-call wall time includes I/O, preprocessing, inference and postprocessing; first call excluded. Run order and CPU state may affect timings.",1,2,(12,6))
    for a,k,title in zip(ax,("mean_predict_wall_ms","median_predict_wall_ms"),("Mean","Median")):
        bars(a,[float(Timing[m,480][k]) for m in M],[float(Timing[m,640][k]) for m in M],M,"Wall time (ms)",True)
        a.set_title(title,weight="bold",color=INK)
    fig.subplots_adjust(top=.75)
    fig.legend(*ax[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.88),ncol=2,frameon=False)
    save(fig,"prediction_wall_time.png")
    require(len(names)==14,"Unexpected chart count")
    return names


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=ROOT/"data"/"processed"/"evaluation"/"day34_higher_resolution_inference")
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args(); run=args.run_dir.resolve()
    print("===== AUTOINSPECT AI - DAY 34 STATISTICAL VISUALIZATION =====")
    rows,snapshots=validate(run)
    print(f"Verified 18 CSV hashes and {sum(EXPECTED.values()):,} data rows.")
    print("Reconstructed 11 derived reports and 2 baseline-check reports; direct count/metric accounting verified.")
    print("Historical baseline: 630/630 count checks and 26,160/26,160 GT event checks matched.")
    effects=rows["resolution_effect.csv"]
    print(f"Pooled F1 regressions: {sum(float(r['delta_f1_percent'])<0 for r in effects)}/15 locked policy comparisons.")
    print(f"FP increases: {sum(int(r['delta_false_positives'])>0 for r in effects)}/15 locked policy comparisons.")
    for s in S:
        r=max((r for r in rows[RAW["overall"]] if int(r["evaluation_resolution"])==s),
               key=lambda r:float(r["f1_percent"]))
        print(f"Best tested pooled F1 at {s}px: {r['model']} / {r['policy']} | {float(r['f1_percent']):.2f}%")
    if args.dry_run:
        print("Dry run completed successfully! No charts created."); return
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.labelcolor":INK,"xtick.color":INK,
                         "ytick.color":INK,"text.color":INK,"axes.titlecolor":INK})
    out=run/"charts"
    if out.exists(): out=run/f"charts_{datetime.now():%Y%m%d_%H%M%S_%f}"
    with TemporaryDirectory(prefix=".day34_charts_",dir=run) as tmp:
        staged=Path(tmp)/"charts"; staged.mkdir()
        files=render(rows,staged)
        prior.snapshots_unchanged(snapshots)
        require(not out.exists(),"Chart destination unexpectedly exists")
        staged.rename(out)
    print(f"Charts generated: {len(files)}")
    print(f"Charts saved to: {out}")
    print("Day 34 visualization completed successfully. No inference, training, labels, weights or policies changed.")

if __name__=="__main__":
    main()
