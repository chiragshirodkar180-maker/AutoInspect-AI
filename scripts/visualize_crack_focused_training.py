"""Day 30: statistical charts from the completed 3 x 2 checkpoint comparison.

Validates existing reports and 18 epoch records. No training, inference,
test evaluation or changes to input reports. Dry-run creates no charts.
"""
from __future__ import annotations

import argparse
import math
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

import compare_crack_focused_training as comparison
import visualize_class_aware_training as previous

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = comparison.OUTPUT
TRAINING = ROOT / "data/processed/training"
MODELS = comparison.MODELS
SIZES = comparison.RESOLUTIONS
CLASSES = comparison.CLASSES
CASES = tuple((m, s) for m in MODELS for s in SIZES)
METRICS = comparison.prior.OVERALL_KEYS
CLASS_METRICS = comparison.prior.CLASS_KEYS
COLORS = ("#94a8bb", "#4e79a4", "#149b96")
INK, GRAY, GRID = "#18324c", "#627487", "#dbe4ec"
MODEL_LABELS = ("Day 20 sorted", "Day 25 class-aware", "Day 30 crack-focused")
CHECKPOINTS = {i["model"]: i for i in comparison.CHECKPOINTS}
require = comparison.require

def number(row, key, upper=None):
    return previous.number(row, key, upper)

def case(row):
    key = (row["model"], int(row["evaluation_resolution"]))
    require(key in CASES, f"Unexpected evaluation case: {key}")
    item = CHECKPOINTS[key[0]]
    for field in ("profile", "subset"):
        require(row[field] == item[field], f"{key} {field} differs")
    for field in ("training_resolution", "training_epochs", "training_annotations",
                  "training_fraction", "scale_augmentation"):
        require(float(row[field]) == item[field], f"{key} {field} differs")
    require(int(row["training_images"]) == 563 and
            abs(float(row["original_training_coverage_percent"]) - 100*563/2816) < .000001,
            f"Training budget differs: {key}")
    return key

def close(a, b, tolerance=.000002):
    return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b)) <= tolerance

def load_reports(run):
    meta = comparison.prior.read_json(run / "experiment_settings.json")
    for key, value in {
        "day": 30, "split": "val", "validation_images": 810, "annotations": 1744,
        "class_counts": dict(zip(CLASSES, comparison.prior.EXPECTED_COUNTS)),
        "evaluation_resolutions": list(SIZES), "settings": comparison.SETTINGS,
        "selected_training_manifest_sha256": comparison.day30.DIGEST,
        "ultralytics_version": "8.4.251", "pytorch_version": "2.16.0+cpu",
        "protected_input_files_unchanged": True, "label_hashes_unchanged": True,
        "historical_baseline_checks": 116,
        "historical_baseline_tolerance_pp": comparison.prior.BASELINE_TOLERANCE_PP,
    }.items():
        require(meta.get(key) == value, f"Unexpected Day 30 setting: {key}")
    diffs = meta["training_argument_differences"]
    require(set(diffs["day20_to_day30"]) == {"data","fraction","name","save_dir"} and
            set(diffs["day25_to_day30"]) == {"data","name","save_dir"},
            "Unexpected controlled training changes")
    require(set(meta["checkpoints"]) == set(MODELS), "Checkpoint metadata differs")
    for model, item in CHECKPOINTS.items():
        saved = meta["checkpoints"][model]
        require(all(saved.get(k) == v for k, v in item.items()), f"Checkpoint profile differs: {model}")
        sha = saved["sha256"]
        require(len(sha) == 64 and all(ch in "0123456789abcdef" for ch in sha),
                "Invalid checkpoint SHA256")
    o_rows = comparison.prior.read_csv(run / "checkpoint_crack_focused_comparison.csv")
    c_rows = comparison.prior.read_csv(run / "checkpoint_per_class_comparison.csv")
    require(len(o_rows) == 6 and len(c_rows) == 36, "Wrong report row counts")
    overall, classes = {}, {}
    for row in o_rows:
        key = case(row)
        require(key not in overall and int(row["validation_images"]) == 810
                and int(row["annotations"]) == 1744, f"Invalid overall row {key}")
        overall[key] = {k: number(row, k, 100) for k in METRICS}
        for k in ("inference_ms", "evaluation_seconds"):
            overall[key][k] = number(row, k)
    for row in c_rows:
        key = case(row)
        c = row["category"]
        require(c in CLASSES and int(row["class_id"]) == CLASSES.index(c)
                and int(row["ground_truth"]) == comparison.prior.EXPECTED_COUNTS[CLASSES.index(c)]
                and (key,c) not in classes, f"Invalid class row: {key}, {c}")
        classes[key,c] = {k: number(row,k,100) for k in CLASS_METRICS}
    require(set(overall) == set(CASES) and set(classes) == {(key,c) for key in CASES for c in CLASSES},
            "Missing evaluation cases")
    for key in CASES:
        for field, cf, cats in (
            ("mAP50_percent","AP50_percent",CLASSES),
            ("mAP50_95_percent","AP50_95_percent",CLASSES),
            ("weak_class_mean_AP50_95_percent","AP50_95_percent",CLASSES[:3])):
            mean = sum(classes[key,c][cf] for c in cats)/len(cats)
            require(close(mean,overall[key][field],.0002), f"Overall/class mean AP differs: {key}, {field}")
    best = max(CASES,key=lambda k:overall[k]["mAP50_95_percent"])
    weak = max(CASES,key=lambda k:overall[k]["weak_class_mean_AP50_95_percent"])
    crack = max(CASES,key=lambda k:classes[k,"crack"]["AP50_95_percent"])
    for field,key,metric,expected in (
        ("best_by_validation_mAP50_95",best,"mAP50_95_percent",overall[best]["mAP50_95_percent"]),
        ("best_by_weak_class_mean_AP50_95",weak,"weak_class_mean_AP50_95_percent",overall[weak]["weak_class_mean_AP50_95_percent"]),
        ("best_by_crack_AP50_95",crack,"AP50_95_percent",classes[crack,"crack"]["AP50_95_percent"])):
        item = meta[field]
        require(case(item)==key and close(item[metric],expected), f"Best result metadata differs: {field}")
    require(meta["best_by_crack_AP50_95"]["category"]=="crack", "Wrong best-crack class")

    expected = comparison.effect_rows(o_rows,c_rows)
    def effect_key(r):
        return (r["baseline_model"],r["candidate_model"],int(r["evaluation_resolution"]),
                r["category"],r["metric"])
    expected = {effect_key(r):r for r in expected}
    effects={}
    for r in comparison.prior.read_csv(run/"crack_focused_training_effect.csv"):
        k=effect_key(r)
        require(k in expected and k not in effects, f"Unexpected effect row: {k}")
        for f in ("baseline_percent","candidate_percent","change_percentage_points"):
            require(close(r[f],expected[k][f]),f"Effect mismatch: {k}, {f}")
        effects[k]=float(r["change_percentage_points"])
    require(set(effects)==set(expected) and len(effects)==66, "Incomplete effect report")

    # Reconcile all 116 saved checks with the fresh metrics and the original reports.
    old20o=comparison.prior.indexed(comparison.prior.read_csv(
        comparison.prior.HISTORICAL/"checkpoint_augmentation_comparison.csv"))
    old20c=comparison.prior.indexed(comparison.prior.read_csv(
        comparison.prior.HISTORICAL/"checkpoint_per_class_comparison.csv"),True)
    d25=comparison.train.resolve(meta["day25_evaluation_report"],ROOT)
    old25o=comparison.index_rows(comparison.prior.read_csv(d25/"checkpoint_class_aware_comparison.csv"),"Day 25")
    old25c=comparison.index_rows(comparison.prior.read_csv(d25/"checkpoint_per_class_comparison.csv"),"Day 25",True)
    expected_history=comparison.historical_checks(o_rows,c_rows,
        {"Day 20":(old20o,old20c),"Day 25":(old25o,old25c)})
    def history_key(r):
        return (r["model"],r["scope"],int(r["evaluation_resolution"]),r["category"],r["metric"])
    history_map={history_key(r):r for r in expected_history}
    found=set()
    for r in comparison.prior.read_csv(run/"historical_baseline_check.csv"):
        k=history_key(r)
        require(k in history_map and k not in found,f"Unexpected historical row: {k}")
        found.add(k)
        e=history_map[k]
        for f in ("historical_percent","repeated_percent","difference_percentage_points"):
            require(close(r[f],e[f]),f"Historical row differs: {k}, {f}")
        require(r["within_tolerance"].strip().lower()==str(e["within_tolerance"]).lower(),
                f"Historical tolerance flag differs: {k}")
    require(found==set(history_map) and len(found)==116,"Incomplete historical report")
    matched=all(r["within_tolerance"] for r in expected_history)
    max_delta=max(abs(r["difference_percentage_points"]) for r in expected_history)
    require(meta["historical_baseline_match"] is matched
            and close(meta["historical_baseline_max_absolute_difference_pp"],max_delta),
            "Historical reproducibility metadata differs")
    return overall,classes,effects,best,weak,crack,matched,max_delta

def load_curves(training):
    keys=("time",)+previous.EPOCH_METRICS+tuple(
        f"{split}/{loss}_loss" for split in ("train","val") for loss in previous.LOSS_TYPES)
    curves={}
    report=comparison.prior.read_json(training/CHECKPOINTS["Day 30"]["profile"]/"day30_experiment_settings.json")
    require(report.get("completed_epochs")==6 and report.get("actual_trainer_dataset_check") is True,
            "Incomplete Day 30 training report")
    for model,item in CHECKPOINTS.items():
        path=training/item["profile"]/"results.csv"
        if model!="Day 30":
            key=(comparison.TRAINING/item["profile"]/"results.csv").relative_to(ROOT).as_posix()
            require(comparison.digest(path)==report["protected_input_sha256"][key],
                    f"Historical training log changed: {model}")
        rows=[{k.strip():v for k,v in row.items()} for row in comparison.prior.read_csv(path)]
        require(len(rows)==6 and [int(float(r["epoch"])) for r in rows]==list(range(1,7)),
                f"Expected six sequential epoch rows: {model}")
        vals={k:[number(r,k,1 if k in previous.EPOCH_METRICS else None) for r in rows] for k in keys}
        require(all(b>=a for a,b in zip(vals["time"],vals["time"][1:])),
                f"Non-monotonic cumulative time: {model}")
        curves[model]=dict(epochs=list(range(1,7)),**vals)
    return curves

def setup():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
        "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
        "axes.spines.top":False,"axes.spines.right":False,
        "axes.titleweight":"bold","figure.facecolor":"white","savefig.facecolor":"white"})

def header(title,note,matched,*,rows=1,cols=1,size=(12,6.8),
           left=.10,right=.95,bottom=.16,top=.78,wspace=.25,hspace=.45):
    fig,axs=plt.subplots(rows,cols,figsize=size,squeeze=False)
    fig.subplots_adjust(left=left,right=right,bottom=bottom,top=top,wspace=wspace,hspace=hspace)
    fig.suptitle("AutoInspect AI - "+title,x=.055,y=.965,ha="left",fontsize=21,weight="bold")
    fig.text(.055,.902,"Day 30 | 563 training images per model | Original validation: 810 images, 1,744 annotations",
             fontsize=10.5,color=GRAY)
    if not matched:
        note+=" Historical baseline differs; investigate before interpreting performance changes."
    fig.text(.055,.035,textwrap.fill(note,width=int(size[0]*12.3)),
             fontsize=9.5,color=GRAY,va="bottom")
    return fig,axs

def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID,linewidth=.8)

def save(fig,out,name):
    fig.savefig(out/name,dpi=180,facecolor="white")
    plt.close(fig)
    print("Saved:",name)

def grouped(ax,values,labels,fmt="%.2f",limit=None):
    x=np.arange(len(labels))
    width=.24
    for i,(v,m,c) in enumerate(zip(values,MODEL_LABELS,COLORS)):
        bars=ax.bar(x+(i-1)*width,v,width=width*.94,color=c,label=m)
        if fmt:
            ax.bar_label(bars,fmt=fmt,padding=3,fontsize=8)
    ax.set_xticks(x,labels)
    if limit is not None:
        ax.set_ylim(0,limit)
    grid(ax)

def legend(fig,ax,y=.855):
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,y),ncol=len(handles),
               frameon=False,fontsize=10)

def panels(out,title,note,labels,field,overall,classes,matched,name,fmt="%.2f",cap=None):
    # field(model,size,category) selects the plotted metric.
    data={s:[[field(m,s,k) for k in range(len(labels))] for m in MODELS] for s in SIZES}
    limit=cap if cap is not None else max(.1,max(max(v) for d in data.values() for v in d)*1.20)
    fig,axs=header(title,note,matched,cols=2,size=(16,7.2),top=.75,bottom=.16,left=.075,wspace=.17)
    for ax,s in zip(axs[0],SIZES):
        grouped(ax,data[s],labels,fmt,limit)
        ax.set_title(f"{s}px evaluation",fontsize=13,pad=9)
        ax.set_ylabel("Metric (%)" if name=="overall_metric_comparison.png" else "AP50-95 (%)")
    legend(fig,axs[0,0])
    save(fig,out,name)

def plot_overall(out,o,c,matched):
    panels(out,"Overall detection metrics","Ultralytics validation metrics; precision and recall are not fixed-confidence operating metrics.",
           ["Precision","Recall","mAP50","mAP50-95"],
           lambda m,s,i:o[m,s][METRICS[i]],o,c,matched,"overall_metric_comparison.png")

def plot_class(out,o,c,matched):
    fig,axs=header("Per-class AP50-95","AP50-95 is average precision across IoU thresholds, not classification accuracy. Every cell uses the identical original validation split.",
                   matched,size=(12,7.5),top=.78,left=.22,right=.89,bottom=.16)
    ax=axs[0,0]
    matrix=np.array([[c[(m,s),cat]["AP50_95_percent"] for m,s in CASES] for cat in CLASSES])
    im=ax.imshow(matrix,cmap="Blues",vmin=0,vmax=100,aspect="auto")
    ax.set_xticks(range(6),[f"{m}\n{s}px" for m,s in CASES])
    ax.set_yticks(range(6),[x.title() for x in CLASSES])
    for i in range(6):
        for j in range(6):
            v=matrix[i,j]
            ax.text(j,i,f"{v:.2f}%",ha="center",va="center",fontsize=11,
                    color="white" if v>55 else INK,weight="bold")
    fig.colorbar(im,ax=ax,pad=.035,label="AP50-95 (%)")
    save(fig,out,"per_class_ap_comparison.png")

def plot_weak(out,o,c,matched):
    panels(out,"Weak-class detection","Expanded scale for dent, scratch and crack; mean AP50-95 gives each of these three classes equal weight.",
           ["Dent","Scratch","Crack","Weak mean"],
           lambda m,s,i:c[(m,s),CLASSES[i]]["AP50_95_percent"] if i<3 else o[m,s][METRICS[4]],
           o,c,matched,"weak_class_ap_comparison.png",fmt="%.2f")

def plot_crack(out,c,matched):
    fig,axs=header("Crack detection comparison",
        "Same-resolution AP50-95 comparisons. Relative improvement starts from a very low baseline; crack performance remains weak.",
        matched,size=(11.8,6.7),top=.77,bottom=.16)
    ax=axs[0,0]
    vals=[[c[(m,s),"crack"]["AP50_95_percent"] for s in SIZES] for m in MODELS]
    grouped(ax,vals,["320px evaluation","480px evaluation"],"%.4f",max(max(v) for v in vals)*1.25)
    ax.set_ylabel("Crack AP50-95 (%)")
    legend(fig,ax)
    save(fig,out,"crack_ap_comparison.png")

def plot_effect(out,effects,matched):
    fig,axs=header("Same-resolution effect of crack-focused selection",
        "Day 30 minus each historical checkpoint at the same evaluation size. Positive values indicate higher metrics, not statistical significance.",
        matched,size=(13,8.7),top=.80,bottom=.135,left=.22,right=.90)
    ax=axs[0,0]
    row_keys=[("all",k) for k in METRICS]+[(c,"AP50_95_percent") for c in CLASSES]
    columns=[(m,s) for m in MODELS[:2] for s in SIZES]
    matrix=np.array([[effects[m,"Day 30",s,cat,metric] for m,s in columns] for cat,metric in row_keys])
    bound=max(.01,float(np.max(np.abs(matrix))))
    im=ax.imshow(matrix,cmap="RdBu",norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound),aspect="auto")
    ax.set_xticks(range(4),[f"vs {m}\n{s}px" for m,s in columns])
    ax.set_yticks(range(11),["Precision","Recall","mAP50","mAP50-95","Weak-class mean AP"]
                  +[c.title()+" AP" for c in CLASSES])
    for i in range(11):
        for j in range(4):
            v=matrix[i,j]
            ax.text(j,i,f"{v:+.4f}",ha="center",va="center",
                    color="white" if abs(v)>bound*.60 else INK,fontsize=10,weight="bold")
    fig.colorbar(im,ax=ax,pad=.035,label="Change (percentage points)")
    save(fig,out,"crack_focused_training_effect.png")

def plot_inference(out,o,matched):
    fig,axs=header("CPU inference time",
        "Ultralytics forward-pass time per image; excludes preprocessing and postprocessing. Single runs do not establish an end-to-end latency improvement.",
        matched,size=(11.8,6.7),top=.77)
    ax=axs[0,0]
    vals=[[o[m,s]["inference_ms"] for s in SIZES] for m in MODELS]
    grouped(ax,vals,["320px evaluation","480px evaluation"],"%.2f",max(max(v) for v in vals)*1.25)
    ax.set_ylabel("Inference time (ms/image)")
    legend(fig,ax)
    save(fig,out,"inference_time_comparison.png")

def plot_curves(out,curves,matched,losses=False):
    if losses:
        fig,axs=header("Training and validation loss",
            "Loss curves are training-log values. Six epochs of declining losses do not establish absence of overfitting.",
            matched,rows=2,cols=3,size=(15,8.5),top=.78,bottom=.12,hspace=.48)
        for j,(loss,name) in enumerate(zip(previous.LOSS_TYPES,("Box loss","Classification loss","DFL loss"))):
            ymax=max(max(curves[m][f"{split}/{loss}_loss"]) for m in MODELS for split in ("train","val"))
            for i,split in enumerate(("train","val")):
                ax=axs[i,j]
                for m,label,color in zip(MODELS,MODEL_LABELS,COLORS):
                    ax.plot(curves[m]["epochs"],curves[m][f"{split}/{loss}_loss"],label=label,
                            color=color,linewidth=2,marker="o")
                ax.set_title(f"{split.title()} - {name}",fontsize=12)
                ax.set_ylabel("Loss")
                ax.set_ylim(0,max(.1,ymax*1.13))
        filename="training_validation_loss.png"
    else:
        fig,axs=header("Epoch-wise validation performance",
            "Values from the six-epoch training logs at 480px, not the standalone matched best-checkpoint evaluations.",
            matched,rows=2,cols=2,size=(13,8.5),top=.78,bottom=.12,hspace=.48)
        for ax,key,label in zip(axs.flat,previous.EPOCH_METRICS,("Precision","Recall","mAP50","mAP50-95")):
            for m,l,c in zip(MODELS,MODEL_LABELS,COLORS):
                ax.plot(curves[m]["epochs"],[100*v for v in curves[m][key]],label=l,
                        color=c,linewidth=2,marker="o")
            ax.set_title(label,fontsize=12)
            ax.set_ylabel("Metric (%)")
            ax.set_ylim(0,100)
        filename="epoch_metric_comparison.png"
    for ax in axs.flat:
        ax.set_xticks(range(1,7))
        ax.set_xlim(.8,6.2)
        ax.set_xlabel("Epoch")
        grid(ax)
    legend(fig,axs[0,0])
    save(fig,out,filename)

def render(out,o,c,effects,curves,matched):
    setup()
    plot_overall(out,o,c,matched)
    plot_class(out,o,c,matched)
    plot_weak(out,o,c,matched)
    plot_crack(out,c,matched)
    plot_effect(out,effects,matched)
    plot_inference(out,o,matched)
    plot_curves(out,curves,matched)
    plot_curves(out,curves,matched,losses=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=DEFAULT,help="Completed Day 30 evaluation directory")
    parser.add_argument("--training-dir",type=Path,default=TRAINING,help="Directory containing all three training logs")
    parser.add_argument("--dry-run",action="store_true",help="Validate without creating charts")
    args=parser.parse_args()
    run=args.run_dir.resolve()
    print("===== AUTOINSPECT AI - DAY 30 STATISTICAL VISUALIZATION =====")
    o,c,e,b,w,cr,matched,delta=load_reports(run)
    curves=load_curves(args.training_dir.resolve())
    print("Verified: 6 overall, 36 per-class, 66 effect, 116 historical and 18 epoch rows.")
    print(f"Historical reproducibility: {'match' if matched else 'DIFFERENCES FOUND'} (max delta {delta:.6f} pp)")
    print(f"Best overall: {b[0]} / {b[1]}px | {o[b]['mAP50_95_percent']:.4f}%")
    print(f"Best weak-class mean: {w[0]} / {w[1]}px | {o[w][METRICS[4]]:.4f}%")
    print(f"Best crack: {cr[0]} / {cr[1]}px | {c[cr,'crack']['AP50_95_percent']:.4f}%")
    if args.dry_run:
        print("Dry run completed successfully! No charts created.")
        return
    out=run/"charts"
    if out.exists():
        out=run/("charts_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    render(out,o,c,e,curves,matched)
    print("Charts generated: 8")
    print(f"Charts saved to: {out}")
    print("Day 30 visualization completed successfully. No source reports or labels changed.")

if __name__=="__main__":
    main()
