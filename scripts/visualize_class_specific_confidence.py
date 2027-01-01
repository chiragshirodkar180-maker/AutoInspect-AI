"""AutoInspect AI — Day 32: validate and visualize direct confidence policies.

Reads full saved Day 32 and Day 31 reports. No model loading, prediction,
training, label changes, or reserved TEST evaluation. Use --dry-run to
validate reports without creating charts.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

import verify_class_specific_confidence as direct

audit, planner, prior = direct.audit, direct.planner, direct.prior_charts
MODELS, SIZES, POLICIES = direct.MODELS, direct.SIZES, direct.POLICIES
NAMES, COUNTS, EVENTS = direct.NAMES, direct.COUNTS, direct.EVENTS
GT_EVENTS, STRATA, TRANSITIONS = direct.GT_EVENTS, direct.STRATA, direct.TRANSITIONS
BASELINE, KEY = direct.BASELINE, direct.KEY
CASES = tuple((m,s) for m in MODELS for s in SIZES)
KEYS = {(*c,p) for c in CASES for p in POLICIES}
SHORT = ("Fixed 0.25","Best global","Crack override","Classwise F1","Pooled optimal")
COLORS = ("#96aabb","#4b769f","#d79245","#7869a8","#139693")
INK, GRAY = "#173149","#617383"
FOCUS = "Day 30"
OTHER = tuple(p for p in POLICIES if p != BASELINE)
STRATUM_NAMES = ("Small + thin","Small only","Thin only","Neither")
REPORTS = ("experiment_settings.json","policy_comparison.csv",
           "per_class_policy_comparison.csv","policy_error_types.csv",
           "policy_effect_vs_best_global.csv","ground_truth_policy_details.csv",
           "crack_geometry_recall.csv","paired_policy_summary.csv",
           "crack_policy_transitions.csv","planned_count_check.csv","global_error_check.csv")
require = direct.require
key = direct.policy_key
reconcile = prior.reconcile


def verify_sources(run, meta, plan_dir, day31_dir, day26_dir):
    """Confirm provenance and reconstruct the archived threshold plan."""
    plan = audit.read_json(plan_dir/"experiment_settings.json")
    require(meta["day32_plan_sha256"] == {f:audit.digest(plan_dir/f) for f in direct.PLAN_FILES},
            "Day 32 planning source hashes differ")
    hashes = {f:audit.digest(day31_dir/f) for f in planner.SOURCE_FILES}
    require(meta["day31_source_sha256"] == plan["day31_source_sha256"] == hashes,
            "Day 31 source hashes differ")
    old = audit.read_json(day31_dir/"experiment_settings.json")
    for field in ("checkpoint_sha256","validation_manifest_sha256","validation_label_sha256"):
        require(meta[field]==plan[field]==old[field],f"Source identity differs: {field}")
    for field in ("ultralytics_version","pytorch_version"):
        require(meta[field]==old[field],f"Evaluation version differs: {field}")
    for k,v in dict(day=32,stage="policy_planning",dataset_split="validation",
                    table_derived=True,new_inference_calls=0,test_evaluated=False,
                    training_performed=False,independent_test_result=False,
                    protected_input_files_unchanged=True,label_hashes_unchanged=True,
                    models=list(MODELS),evaluation_resolutions=list(SIZES),
                    evaluated_images=810,evaluated_annotations=1744,
                    class_names=list(NAMES),class_counts=dict(zip(NAMES,COUNTS)),
                    thresholds=list(direct.T),policies=planner.POLICY_DESCRIPTION,
                    grid_combinations_per_model_resolution=12**6,
                    source_count_reproducibility=dict(checks=1680,differences=0)).items():
        require(plan.get(k)==v,f"Planning setting differs: {k}")
    oi,ci,old_errors,*_ = prior.load_reports(day31_dir,day26_dir)
    vectors,overall,classes,traces = {},[],[],[]
    for m,s in CASES:
        case = dict(model=m,evaluation_resolution=s)
        groups=tuple(tuple(planner.Option(t,int(ci[m,s,t,c]["ground_truth"]),
                         int(ci[m,s,t,c]["true_positives"]),int(ci[m,s,t,c]["false_positives"]))
                     for t in direct.T) for c in range(len(NAMES)))
        chosen,steps=planner.select_policies(groups,direct.T,audit.FIXED)
        require(steps[-1]["maximum_integer_residual"]==0,"Missing exact certificate")
        traces.extend({**case,**r} for r in steps)
        for p,opts in chosen.items():
            vectors[m,s,p]=tuple(o.threshold for o in opts)
            a,b=direct.policy_rows(case,p,opts)
            overall.append(a); classes.extend(b)
            if p in ("fixed_025",BASELINE):
                require(planner.count_tuple(a)==planner.count_tuple(oi[m,s,opts[0].threshold]),
                        "Global policy counts differ from Day 31")
    for metadata in (meta,plan):
        saved=direct.index_unique(metadata["policy_thresholds"],key)
        require(set(saved)==KEYS and all(saved[k]["thresholds"]==dict(zip(NAMES,v))
                                       for k,v in vectors.items()),"Policy thresholds differ")
    reconcile(plan_dir,"policy_comparison.csv",overall,KEY)
    reconcile(plan_dir,"per_class_policy_comparison.csv",classes,(*KEY,"class_id"))
    reconcile(plan_dir,"policy_effect_vs_best_global.csv",direct.effect_rows(overall),
              (*KEY,"baseline_policy"))
    reconcile(plan_dir,"pooled_optimizer_trace.csv",traces,("model","evaluation_resolution","iteration"))
    return SimpleNamespace(vectors=vectors,planned=direct.index_unique(overall,key),
             planned_class=direct.index_unique(classes,lambda r:(*key(r),int(r["class_id"]))),
             old_errors=old_errors,traces=traces)


def validate_direct(run,meta,source):
    """Recalculate direct metrics and summary tables from count and GT data."""
    expected=dict(day=32,stage="direct_policy_verification",dataset_split="validation",
        table_derived=False,smoke_test=False,training_performed=False,test_evaluated=False,
        independent_test_result=False,models=list(MODELS),evaluation_resolutions=list(SIZES),
        policies=planner.POLICY_DESCRIPTION,original_validation_images=810,
        original_validation_annotations=1744,evaluated_images=810,evaluated_annotations=1744,
        evaluated_class_counts=dict(zip(NAMES,COUNTS)),inference_confidence=.01,
        match_iou=.5,lower_iou=.1,nms_iou=.7,max_det=300,device="cpu",
        geometry_projection=480,small_area_threshold=1024,thin_short_side_threshold=16,
        threshold_grid=list(direct.T),fixed_comparison_threshold=.25,
        protected_input_files_unchanged=True,label_hashes_unchanged=True,
        planned_count_check=dict(status="match",checks=1050,differences=0),
        global_error_check=dict(status="match",checks=84,differences=0),inference_calls=4860)
    for k,v in expected.items():
        require(meta.get(k)==v,f"Unexpected full direct verification setting: {k}")
    vectors=source.vectors
    case_meta=direct.index_unique(meta["cases"],lambda r:(r["model"],int(r["evaluation_resolution"])))
    require(set(case_meta)==set(CASES),"Missing or duplicate case metadata")
    for (m,s),r in case_meta.items():
        distinct=len({vectors[m,s,p] for p in POLICIES})
        require(r["images_analyzed"]==r["inference_calls"]==810 and
                r["ground_truth_annotations"]==1744 and r["class_counts"]==dict(zip(NAMES,COUNTS)) and
                r["distinct_policies"]==distinct and r["rematch_calls"]==810*distinct and
                0<=r["images_reaching_max_det"]<=810 and
                r["checkpoint"].replace("\\","/")==audit.CHECKPOINTS[m].relative_to(audit.ROOT).as_posix(),
                "Direct case metadata differs")
    require(meta["rematch_calls"]==sum(r["rematch_calls"] for r in case_meta.values()),
            "Rematch total differs")

    raw=direct.index_unique(audit.read_csv(run/"per_class_policy_comparison.csv"),
                            lambda r:(*key(r),int(r["class_id"])))
    require(set(raw)=={(*k,c) for k in KEYS for c in range(6)},"Invalid direct class keys")
    overall,classes=[],[]
    for m,s in CASES:
        for p in POLICIES:
            opts=[]
            for c,g in enumerate(COUNTS):
                r=raw[m,s,p,c]
                tp,fp=int(r["true_positives"]),int(r["false_positives"])
                require(r["class"]==NAMES[c] and int(r["ground_truth"])==g and
                        0<=tp<=g and fp>=0 and float(r["threshold"])==vectors[m,s,p][c],
                        "Invalid direct class row")
                opts.append(planner.Option(vectors[m,s,p][c],g,tp,fp))
            a,b=direct.policy_rows(dict(model=m,evaluation_resolution=s),p,opts)
            overall.append(a); classes.extend(b)
    O=direct.index_unique(overall,key)
    C=direct.index_unique(classes,lambda r:(*key(r),int(r["class_id"])))
    reconcile(run,"policy_comparison.csv",overall,KEY)
    reconcile(run,"per_class_policy_comparison.csv",classes,(*KEY,"class_id"))
    reconcile(run,"policy_effect_vs_best_global.csv",direct.effect_rows(overall),(*KEY,"baseline_policy"))

    E={}
    for r in audit.read_csv(run/"policy_error_types.csv"):
        k=(*key(r),r["error_type"])
        require(k[:3] in KEYS and k[-1] in EVENTS and k not in E and int(r["count"])>=0,
                "Invalid or duplicate error row")
        E[k]=int(r["count"])
    require(set(E)=={(*k,e) for k in KEYS for e in EVENTS},"Missing error rows")
    for k,r in O.items():
        pair=sum(E[*k,e] for e in audit.previous.ERROR_TYPES[:3])
        require(E[*k,"true_positive"]==r["true_positives"] and
                pair+E[*k,"extra_overlapping_prediction"]+E[*k,"unmatched_prediction"]==r["false_positives"] and
                pair+E[*k,"missed_ground_truth"]==r["false_negatives"],"Direct error totals differ")

    checks=direct.count_checks(overall,classes,source.planned,source.planned_class)
    history=direct.global_error_checks([dict(model=k[0],evaluation_resolution=k[1],
                policy=k[2],error_type=k[3],count=v) for k,v in E.items()],vectors,source.old_errors)
    require(len(checks)==1050 and len(history)==84 and all(r["match"]==1 for r in checks+history),
            "Direct count reproducibility differs")
    reconcile(run,"planned_count_check.csv",checks,(*KEY,"scope","class_id","metric"))
    reconcile(run,"global_error_check.csv",history,(*KEY,"threshold","error_type"))

    # Reconstruct all detailed GT relationships, including cross-policy changes.
    identity, records, stats, geom_hist = {},{},Counter(),Counter()
    for r in audit.read_csv(run/"ground_truth_policy_details.csv"):
        k=key(r); obj=(r["image"],int(r["gt_index"])); c=int(r["class_id"])
        geom={f:float(r[f]) for f in ("projected_area","projected_short_side")}
        geom.update({f:int(r[f]) for f in ("small","thin")})
        require(k in KEYS and 0<=c<6 and r["class"]==NAMES[c] and r["event"] in GT_EVENTS and
                obj[0] and obj[1]>=0 and int(r["image_width"])>0 and int(r["image_height"])>0 and
                all(math.isfinite(geom[f]) and geom[f]>0 for f in ("projected_area","projected_short_side")) and
                geom["small"]==int(geom["projected_area"]<1024) and
                geom["thin"]==int(geom["projected_short_side"]<16) and
                float(r["gt_class_threshold"])==vectors[k][c] and (*k,*obj) not in records,
                "Invalid or duplicate detailed GT row")
        ident=(c,int(r["image_width"]),int(r["image_height"]),*geom.values())
        require(identity.setdefault(obj,ident)==ident,"GT identity/geometry changed")
        records[*k,*obj]=r["event"]
        stats[*k,c,r["event"]]+=1
        if c==2: geom_hist[*k,direct.stratum(geom),r["event"]]+=1
    require(len(identity)==1744 and len(records)==52320 and len({x[0] for x in identity})<=810,
            "Incomplete detailed GT identities")
    require(tuple(sum(v[0]==c for v in identity.values()) for c in range(6))==COUNTS,
            "GT class totals differ")
    for k in KEYS:
        require(all((*k,*obj) in records for obj in identity),"Missing GT event")
        for c in range(6):
            require(sum(stats[*k,c,e] for e in GT_EVENTS)==COUNTS[c] and
                    stats[*k,c,"true_positive"]==C[*k,c]["true_positives"],"GT class events differ")
        require(all(sum(stats[*k,c,e] for c in range(6))==E[*k,e] for e in GT_EVENTS),
                "GT event totals differ")
    geometry,paired,cracks=[],[],[]
    for m,s in CASES:
        case=dict(model=m,evaluation_resolution=s)
        for p in POLICIES:
            k=(m,s,p)
            for stratum in STRATA:
                sub={e:geom_hist[*k,stratum,e] for e in GT_EVENTS}
                n=sum(sub.values()); tp=sub["true_positive"]
                geometry.append({**case,"policy":p,"stratum":stratum,"ground_truth":n,
                    "true_positives":tp,"false_negatives":n-tp,
                    "recall_percent":round(100*tp/n,4) if n else "",**{e:sub[e] for e in GT_EVENTS[1:]}})
            if p==BASELINE: continue
            hist=Counter()
            for obj,ident in identity.items():
                c,w,h,area,short,small,thin=ident
                before=records[m,s,BASELINE,*obj]; after=records[*k,*obj]
                trans=direct.transition(before,after)
                for group,ids in direct.GROUPS:
                    if c in ids: hist[group,trans]+=1
                if c==2:
                    cracks.append({**case,"baseline_policy":BASELINE,"policy":p,
                        "image":obj[0],"gt_index":obj[1],"projected_area":area,
                        "projected_short_side":short,"small":small,"thin":thin,
                        "baseline_event":before,"candidate_event":after,"transition":trans})
            for group,ids in direct.GROUPS:
                h={t:hist[group,t] for t in TRANSITIONS}
                a=h["both_matched"]+h["baseline_only"]; b=h["both_matched"]+h["candidate_only"]
                paired.append({**case,"baseline_policy":BASELINE,"policy":p,"class_group":group,
                              "ground_truth":sum(h.values()),**h,"baseline_true_positives":a,
                              "candidate_true_positives":b,"net_tp_change":b-a})
    for fn,rows,keys in (
        ("crack_geometry_recall.csv",geometry,(*KEY,"stratum")),
        ("paired_policy_summary.csv",paired,(*KEY,"baseline_policy","class_group")),
        ("crack_policy_transitions.csv",cracks,(*KEY,"baseline_policy","image","gt_index"))):
        reconcile(run,fn,rows,keys)
    return SimpleNamespace(O=O,C=C,E=E,G=direct.index_unique(geometry,lambda r:(*key(r),r["stratum"])),
             P=direct.index_unique(paired,lambda r:(*key(r),r["class_group"])),vectors=vectors,
             traces=source.traces,meta=meta)


# Chart helpers: consistent palette, direct labels, common scales across panels.
def figure(title,note,rows=1,cols=1,size=(12,6.7),top=.73,bottom=.17):
    fig,axs=plt.subplots(rows,cols,figsize=size,squeeze=False)
    fig.suptitle("AutoInspect AI - "+title,x=.065,y=.975,ha="left",fontsize=22,weight="bold")
    fig.text(.065,.875,"Day 32 | 810 validation images, 1,744 annotations | Match IoU 0.50",
             fontsize=11,color=GRAY)
    fig.text(.065,.035,note,fontsize=10,color=GRAY,wrap=True)
    fig.subplots_adjust(left=.10,right=.95,top=top,bottom=bottom,hspace=.48,wspace=.28)
    return fig,axs

def save(fig,out,name):
    fig.savefig(out/(name+".png"),dpi=180,facecolor="white",bbox_inches="tight",pad_inches=.16)
    plt.close(fig)
    print("Saved:",name+".png")

def legend(fig,ax,ncol=5):
    fig.legend(*ax.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.52,.835),
               ncol=ncol,frameon=False,fontsize=10)

def grid(ax):
    ax.grid(axis="y",color="#dce3e8",linewidth=.8); ax.set_axisbelow(True)

def heat(ax,a,x,y,label,fmt=".2f",cmap="Blues",vmin=0,vmax=None):
    image=ax.imshow(a,aspect="auto",cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_xticks(range(len(x)),x,fontsize=9)
    ax.set_yticks(range(len(y)),y,fontsize=10)
    for i in range(len(y)):
        for j in range(len(x)):
            v=a[i,j]; rgba=image.cmap(image.norm(v))
            lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            ax.text(j,i,format(v,fmt),ha="center",va="center",fontsize=10,weight="bold",
                    color="white" if lum<.52 else INK)
    ax.set_title(label,fontsize=12,weight="bold")
    return image

def grouped(ax,labels,series,ylabel,fmt="%.2f",limit=None):
    x=np.arange(len(labels)); width=.8/len(series)
    for i,(name,color,vals) in enumerate(series):
        b=ax.bar(x+(i-(len(series)-1)/2)*width,vals,width*.93,label=name,color=color)
        ax.bar_label(b,fmt=fmt,padding=3,fontsize=7.5)
    ax.set_xticks(x,labels,fontsize=9)
    ax.set_ylabel(ylabel); ax.set_ylim(0,limit or max(1,ax.get_ylim()[1])*1.15)
    grid(ax)

def plot_metrics(d,out):
    cases=[f"{m} / {s}px" for m,s in CASES]
    for metric,title,filename in (
        ("f1_percent","Pooled F1 by confidence policy","pooled_f1_policy_comparison"),
        ("macro_f1_percent","Macro F1 by confidence policy","macro_f1_policy_comparison"),
        ("crack_f1_percent","Crack F1 by confidence policy","crack_f1_policy_comparison")):
        a=np.array([[d.O[m,s,p][metric] for p in POLICIES] for m,s in CASES])
        fig,axs=figure(title,"Directly rematched validation predictions. Thresholds selected on this same split; not independent test results.",size=(12,7.4),top=.79)
        im=heat(axs[0,0],a,SHORT,cases,"F1 (%)",vmax=max(1,a.max()*1.1))
        fig.subplots_adjust(left=.19,right=.9)
        fig.colorbar(im,ax=axs[0,0],fraction=.035,pad=.03,label="F1 (%)")
        save(fig,out,filename)

def plot_thresholds(d,out):
    fig,axs=figure("Class-specific confidence thresholds",
        "Each cell is a post-NMS confidence filter. Best global and fixed policies use a common threshold.",
        rows=3,cols=2,size=(15,13),top=.83,bottom=.11)
    for ax,(m,s) in zip(axs.ravel(),CASES):
        a=np.array([d.vectors[m,s,p] for p in POLICIES])
        im=heat(ax,a,[n.title() for n in NAMES],SHORT,f"{m} / {s}px",vmax=.90)
        ax.tick_params(axis="x",rotation=20)
    fig.subplots_adjust(left=.14,right=.91,hspace=.56,wspace=.52)
    fig.colorbar(im,ax=list(axs.ravel()),fraction=.018,pad=.025,label="Confidence threshold")
    save(fig,out,"class_specific_thresholds")

def plot_focus(d,out):
    fig,axs=figure("Day 30 policy comparison",
        "Pooled F1 weights annotations; macro F1 weights classes equally. Crack F1 covers only crack detections.",
        cols=2,size=(14,7))
    metrics=("f1_percent","macro_f1_percent","crack_f1_percent")
    for ax,s in zip(axs[0],SIZES):
        grouped(ax,("Pooled F1","Macro F1","Crack F1"),[(SHORT[i],COLORS[i],
                [d.O[FOCUS,s,p][f] for f in metrics]) for i,p in enumerate(POLICIES)],"F1 (%)",limit=100)
        ax.set_title(f"{s}px evaluation")
    legend(fig,axs[0,0]); save(fig,out,"day30_policy_metrics")

    fig,axs=figure("Day 30 detection counts",
        "TP + FN = 1,744 for every policy. Lowering a class confidence can recover objects and admit false positives.",
        cols=2,size=(15,7))
    for ax,s in zip(axs[0],SIZES):
        grouped(ax,("TP","FP","FN"),[(SHORT[i],COLORS[i],[d.O[FOCUS,s,p][f] for f in
                 ("true_positives","false_positives","false_negatives")]) for i,p in enumerate(POLICIES)],
                "Count","%.0f",limit=1800)
        ax.set_title(f"{s}px evaluation")
    legend(fig,axs[0,0]); save(fig,out,"day30_policy_counts")

    fig,axs=figure("Day 30 crack detection trade-off",
        "Each policy has 177 annotated cracks. Shared crack thresholds can give identical counts; false positives are not missed annotations.",
        cols=2,size=(14,7))
    for ax,s in zip(axs[0],SIZES):
        vals=[(SHORT[i],COLORS[i],[d.O[FOCUS,s,p]["crack_"+f] for f in
                 ("true_positives","false_positives","false_negatives")]) for i,p in enumerate(POLICIES)]
        grouped(ax,("Correct matches","False positives","Missed cracks"),vals,"Count","%.0f")
        ax.set_title(f"{s}px evaluation")
    y=max(ax.get_ylim()[1] for ax in axs[0])
    for ax in axs[0]: ax.set_ylim(0,y)
    legend(fig,axs[0,0]); save(fig,out,"day30_crack_tradeoff")

    fig,axs=figure("Day 30 per-class F1",
        "Classwise F1 optimizes each class independently; pooled optimization can sacrifice a weak class.",
        cols=2,size=(15,7.1),top=.78)
    for ax,s in zip(axs[0],SIZES):
        a=np.array([[d.C[FOCUS,s,p,c]["f1_percent"] for p in POLICIES] for c in range(6)])
        im=heat(ax,a,SHORT,[n.title() for n in NAMES],f"{s}px",vmax=100)
        ax.tick_params(axis="x",rotation=30)
    fig.subplots_adjust(left=.13,right=.9,wspace=.43,bottom=.21)
    fig.colorbar(im,ax=list(axs[0]),fraction=.025,pad=.035,label="F1 (%)")
    save(fig,out,"day30_per_class_f1")

    fig,axs=figure("Day 30 effects versus best global",
        "Changes in percentage points at the same resolution. Descriptive differences, not statistical significance.",
        cols=2,size=(15,7.4),top=.78)
    fields=("precision_percent","recall_percent","f1_percent","macro_f1_percent",
            "weak_class_recall_percent","crack_f1_percent")
    labels=("Precision","Recall","Pooled F1","Macro F1","Weak recall","Crack F1")
    arrays=[np.array([[d.O[FOCUS,s,p][f]-d.O[FOCUS,s,BASELINE][f] for p in OTHER] for f in fields])
            for s in SIZES]
    v=max(1,*[np.max(abs(a)) for a in arrays])
    for ax,s,a in zip(axs[0],SIZES,arrays):
        im=heat(ax,a,[SHORT[POLICIES.index(p)] for p in OTHER],labels,f"{s}px",
                fmt="+.2f",cmap="RdBu",vmin=-v,vmax=v)
        ax.tick_params(axis="x",rotation=25)
    fig.subplots_adjust(left=.14,right=.90,bottom=.21,wspace=.45)
    fig.colorbar(im,ax=list(axs[0]),fraction=.025,pad=.03,label="Percentage points")
    save(fig,out,"day30_policy_effect")

def plot_geometry_and_pairs(d,out):
    fig,axs=figure("Day 30 crack recall by geometry",
        "Exclusive strata at nominal 480px: small area < 1,024 px²; thin shorter side < 16px. Empty strata are N/A.",
        cols=2,size=(15,7.2))
    for ax,s in zip(axs[0],SIZES):
        x=np.arange(len(STRATA)); w=.16
        for i,p in enumerate(POLICIES):
            rows=[d.G[FOCUS,s,p,st] for st in STRATA]
            vals=[float(r["recall_percent"]) if r["ground_truth"] else 0 for r in rows]
            b=ax.bar(x+(i-2)*w,vals,w*.92,color=COLORS[i],label=SHORT[i])
            ax.bar_label(b,labels=[str(r["true_positives"]) if r["ground_truth"] else "N/A" for r in rows],
                         padding=3,fontsize=8)
        ax.set_xticks(x,[f"{label}\n(n={d.G[FOCUS,s,BASELINE,st]['ground_truth']})" for label,st in zip(STRATUM_NAMES,STRATA)],fontsize=9)
        ax.set_ylabel("Recall (%)"); ax.set_title(f"{s}px | labels = correct matches"); grid(ax)
    y=max(ax.get_ylim()[1] for ax in axs[0])*1.15
    for ax in axs[0]: ax.set_ylim(0,max(1,y))
    legend(fig,axs[0,0]); save(fig,out,"day30_crack_geometry_recall")

    fig,axs=figure("Day 30 paired crack detection changes",
        "Same ground-truth objects compared with the best global policy at each resolution. Segments below 8 are unlabeled.",
        cols=2,size=(14,7.3))
    labels=("Both matched","Global only","Candidate only","Neither")
    colors=("#4b769f","#d79245","#139693","#c8d2db")
    for ax,s in zip(axs[0],SIZES):
        x=np.arange(len(OTHER)); bottom=np.zeros(len(x))
        for t,label,color in zip(TRANSITIONS,labels,colors):
            vals=np.array([d.P[FOCUS,s,p,"crack"][t] for p in OTHER])
            b=ax.bar(x,vals,bottom=bottom,color=color,label=label,width=.72)
            ax.bar_label(b,labels=[str(v) if v>=8 else "" for v in vals],label_type="center",fontsize=10)
            bottom+=vals
        ax.set_xticks(x,[SHORT[POLICIES.index(p)] for p in OTHER],rotation=20,fontsize=9)
        ax.set_ylim(0,190); ax.set_ylabel("Crack annotations"); ax.set_title(f"{s}px evaluation"); grid(ax)
    legend(fig,axs[0,0],4); save(fig,out,"day30_crack_paired_transitions")

    fig,axs=figure("Day 30 paired weak-class matches",
        "Net change = candidate-only minus global-only matches; weak classes pool dent, scratch and crack annotations.",
        cols=2,size=(13,6.7))
    for ax,s in zip(axs[0],SIZES):
        x=np.arange(len(OTHER)); vals=[d.P[FOCUS,s,p,"weak classes"]["net_tp_change"] for p in OTHER]
        b=ax.bar(x,vals,color=[COLORS[POLICIES.index(p)] for p in OTHER])
        ax.bar_label(b,fmt="%+.0f",padding=4,fontsize=10)
        ax.axhline(0,color=GRAY,linewidth=.8); ax.set_xticks(x,[SHORT[POLICIES.index(p)] for p in OTHER],rotation=20,fontsize=9)
        ax.set_title(f"{s}px evaluation"); ax.set_ylabel("Net correct matches"); grid(ax)
    lo=min(ax.get_ylim()[0] for ax in axs[0]); hi=max(ax.get_ylim()[1] for ax in axs[0])
    for ax in axs[0]: ax.set_ylim(lo-2,hi+2)
    save(fig,out,"day30_weak_class_paired_changes")

def plot_errors(d,out):
    fig,axs=figure("Day 30 error types by policy",
        "Classification and localization pairing errors contribute to both FP and FN. Other categories count one side only.",
        rows=2,cols=1,size=(14,11),top=.77,bottom=.11)
    labels=("Classification","Localization","Class + location","Extra overlapping","Unmatched prediction","Missed GT")
    for ax,s in zip(axs[:,0],SIZES):
        grouped(ax,labels,[(SHORT[i],COLORS[i],[d.E[FOCUS,s,p,e] for e in EVENTS[1:]])
                          for i,p in enumerate(POLICIES)],"Error events","%.0f")
        ax.set_title(f"{s}px evaluation")
    legend(fig,axs[0,0]); save(fig,out,"day30_policy_error_types")

def plot_optimizer(d,out):
    fig,axs=figure("Exact pooled-F1 optimizer convergence",
        "Each iteration selects the best integer-residual option per class. Final zero residual certifies the finite 12⁶ grid only.",
        cols=2,size=(13,6.5))
    for ax,s in zip(axs[0],SIZES):
        for i,m in enumerate(MODELS):
            rows=[r for r in d.traces if r["model"]==m and r["evaluation_resolution"]==s]
            ax.plot([r["iteration"] for r in rows],[r["selected_pooled_f1_percent"] for r in rows],
                    marker="o",label=m,color=(COLORS[0],COLORS[1],COLORS[4])[i],linewidth=2)
        ax.set_title(f"{s}px evaluation"); ax.set_xlabel("Fractional optimization iteration")
        ax.set_ylabel("Selected pooled F1 (%)"); ax.xaxis.set_major_locator(MaxNLocator(integer=True)); grid(ax)
    lo=min(r["selected_pooled_f1_percent"] for r in d.traces)
    hi=max(r["selected_pooled_f1_percent"] for r in d.traces)
    for ax in axs[0]: ax.set_ylim(max(0,lo-1),min(100,hi+1))
    legend(fig,axs[0,0],3); save(fig,out,"pooled_optimizer_convergence")

def plot_reproducibility(d,out):
    fig,axs=figure("Direct policy reproducibility",
        "Count agreement checks the saved plan and historical global-policy errors. It is not an independent generalization test.",
        size=(11,5.9),top=.72)
    ax=axs[0,0]; labels=("Planned policy counts","Day 31 global error counts")
    totals=[d.meta["planned_count_check"]["checks"],d.meta["global_error_check"]["checks"]]
    b=ax.barh(labels,totals,color="#139693",height=.48)
    ax.bar_label(b,labels=[f"{n:,}/{n:,} matched" for n in totals],padding=7,fontsize=12)
    ax.invert_yaxis(); ax.set_xlim(0,max(totals)*1.3); ax.set_xlabel("Count checks")
    fig.subplots_adjust(left=.28); ax.grid(axis="x",color="#dce3e8"); ax.set_axisbelow(True)
    save(fig,out,"direct_verification_reproducibility")

def render(data,out):
    prior.setup()
    plot_metrics(data,out); plot_thresholds(data,out); plot_focus(data,out)
    plot_geometry_and_pairs(data,out); plot_errors(data,out)
    plot_optimizer(data,out); plot_reproducibility(data,out)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=direct.OUTPUT,help="Full verification report directory")
    parser.add_argument("--plan-dir",type=Path,help="Override saved plan directory")
    parser.add_argument("--day31-dir",type=Path,help="Override saved Day 31 directory")
    parser.add_argument("--day26-dir",type=Path,help="Override saved Day 26 directory")
    parser.add_argument("--dry-run",action="store_true",help="Validate all reports without creating charts")
    args=parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 32 STATISTICAL VISUALIZATION =====")
    run=args.run_dir.resolve()
    snapshots={run/f:audit.digest(run/f) for f in REPORTS}
    meta=audit.read_json(run/"experiment_settings.json")
    require(meta.get("smoke_test") is False and meta.get("stage")=="direct_policy_verification",
            "Select a full direct verification run, not smoke output")
    plan_dir=Path(args.plan_dir or meta["plan_dir"]).resolve()
    day31_dir=Path(args.day31_dir or meta["day31_dir"]).resolve()
    day26_dir=Path(args.day26_dir or meta["day26_dir"]).resolve()
    source=verify_sources(run,meta,plan_dir,day31_dir,day26_dir)
    snapshots.update({plan_dir/f:audit.digest(plan_dir/f) for f in direct.PLAN_FILES})
    snapshots.update({day31_dir/f:audit.digest(day31_dir/f) for f in planner.SOURCE_FILES})
    data=validate_direct(run,meta,source)
    require(all(audit.digest(p)==h for p,h in snapshots.items()),"A source report changed")
    print("Verified: 30 overall, 180 per-class, 210 error, 24 effect, 52,320 GT detail,")
    print("120 crack geometry, 192 paired and 4,248 crack transition rows.")
    print("Planned count checks: 1,050/1,050; historical global error checks: 84/84.")
    print("All six optimizer certificates: zero integer residual.")
    for field,label in (("f1_percent","Pooled F1"),("macro_f1_percent","Macro F1"),("crack_f1_percent","Crack F1")):
        best=max(r[field] for r in data.O.values())
        winners=[f"{r['model']} / {r['evaluation_resolution']}px / {r['policy']}"
                 for r in data.O.values() if r[field]==best]
        print(f"Best {label}: {best:.2f}% | "+"; ".join(winners))
    if args.dry_run:
        print("Dry run completed successfully! No charts created.")
        return
    out=run/"charts"
    if out.exists(): out=run/f"charts_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(exist_ok=False)
    render(data,out)
    require(all(audit.digest(p)==h for p,h in snapshots.items()),"A source report changed")
    print(f"Charts generated: {len(list(out.glob('*.png')))}")
    print(f"Charts saved to: {out}")
    print("Day 32 visualization completed successfully. No inference, training, labels or weights changed.")

if __name__=="__main__":
    main()
