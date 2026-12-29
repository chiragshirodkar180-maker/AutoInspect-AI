"""Day 24: verify and visualize class-aware subset reports (no model execution)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import tempfile
from pathlib import Path, PurePosixPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data/processed/evaluation/day24_class_aware_subset"
NAMES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
LABELS = ("Dent", "Scratch", "Crack", "Glass\nshatter", "Lamp\nbroken", "Tire\nflat")
GROUPS = ("day20_sorted", "seeded_random", "day24_class_aware")
DISPLAY = ("Day 20 sorted", "Seeded random", "Day 24 class-aware")
N, BUDGET, ANNOTATIONS = 2816, 563, 6211
FRACTION = BUDGET / N
FULL = (1806, 2560, 651, 475, 494, 225)
PILOT = (336, 383, 109, 143, 120, 100)
BINS = ("area < 1024", "area >= 1024", "short side < 16", "short side >= 16")
FEATURES = ([f"annotations:{n}" for n in NAMES] +
            [f"images_with_class:{n}" for n in NAMES] +
            [f"small:{n}" for n in NAMES[:3]] +
            [f"thin:{n}" for n in NAMES[:3]] + ["empty_label_images"])
WEIGHTS = [5, 5, 5, 4, 4, 4] + [2]*6 + [1]*7
NAVY, TEAL, SLATE, ORANGE, GRID = "#193349", "#13a89e", "#8ca1b6", "#d48640", "#dce3e9"
COLORS = (SLATE, ORANGE, TEAL)
plt.rcParams.update({"font.size": 11, "text.color": NAVY, "axes.labelcolor": NAVY,
                     "axes.titlecolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "axes.grid": False, "grid.color": GRID,
                     "grid.linewidth": .8, "legend.frameon": False, "figure.facecolor": "white"})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(rows, keys, expected):
    out = {tuple(r[k] for k in keys): r for r in rows}
    require(len(rows) == len(out) == expected, f"Wrong or duplicate records for {keys}")
    return out


def close(x, y):
    return math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-8)


def pct(n, d):
    return 100.0 * n / d if d else None


def pct_equal(x, n, d):
    return close(x, pct(n, d)) if d else x == ""


def sha_names(names):
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def validate(report):
    m = json.loads((report / "experiment_settings.json").read_text(encoding="utf-8-sig"))
    require(m.get("day") == 24 and m["dataset_split"] == "train"
            and m["no_training"] is True and m["no_inference"] is True
            and m["validation_or_test_scanned"] is False
            and m["loader_manifest_verified"] is True
            and m["full_images"] == N and m["selected_images"] == BUDGET
            and m["full_annotation_rows"] == ANNOTATIONS
            and m["seed"] == 42 and m["swap_proposals"] == 100000
            and 0 <= m["accepted_swaps"] <= m["swap_proposals"]
            and close(m["target_fraction"], FRACTION)
            and m["recommended_training_fraction"] == 1.0,
            "Unexpected Day 24 settings")
    require(m["feature_weights"] == dict(zip(FEATURES, WEIGHTS)),
            "Objective feature weights differ")
    im = csv_rows(report / "image_selection.csv")
    g = index(csv_rows(report / "subset_summary.csv"), ("subset",), 3)
    c = index(csv_rows(report / "class_coverage.csv"), ("subset", "class_id"), 18)
    z = index(csv_rows(report / "geometry_coverage.csv"), ("subset", "class_id", "bin"), 72)
    f = index(csv_rows(report / "objective_features.csv"), ("subset", "feature"), 57)
    require(len(im) == N and [int(r["order"]) for r in im] == list(range(1, N+1)),
            "Unexpected image manifest order")
    paths = [r["image"] for r in im]
    require(len(set(paths)) == N and len({r["label"] for r in im}) == N, "Duplicate paths")
    require(all(not PurePosixPath(p).is_absolute() and ".." not in PurePosixPath(p).parts
                and "\\" not in p for p in paths), "Invalid relative training image path")
    require(all(r["label"] == PurePosixPath(r["image"]).with_suffix(".txt").as_posix()
                for r in im), "Image/label path mismatch")
    require(all(r[k] in ("0", "1") for r in im for k in GROUPS), "Invalid selection flags")
    selections = {k: [i for i,r in enumerate(im) if r[k] == "1"] for k in GROUPS}
    require(all(len(v) == BUDGET for v in selections.values()), "Wrong subset size")
    require(selections[GROUPS[0]] == list(range(BUDGET)), "Historical sorted subset mismatch")
    require(selections[GROUPS[1]] == sorted(random.Random(42).sample(range(N), BUDGET)),
            "Seeded random manifest mismatch")
    require(len(set(selections[GROUPS[1]]) - set(selections[GROUPS[2]])) <= m["accepted_swaps"],
            "Selection change exceeds accepted swaps")
    for group, key in zip(GROUPS, ("day23_pilot_manifest_sha256",
                                  "random_manifest_sha256", "selected_manifest_sha256")):
        require(sha_names([paths[i] for i in selections[group]]) == m[key],
                f"Relative manifest SHA256 mismatch: {group}")
    selected = [paths[i] for i in selections[GROUPS[2]]]
    portable = (report / "selected_images_relative.txt").read_text(encoding="utf-8-sig").splitlines()
    require(portable == selected, "Portable selected path list mismatch")
    loader = report / "train_class_aware.txt"
    require(hashlib.sha256(loader.read_bytes()).hexdigest() == m["selected_loader_file_sha256"],
            "Absolute loader file SHA256 mismatch")
    cfg = yaml.safe_load((report / "data_class_aware.yaml").read_text(encoding="utf-8-sig"))
    require(cfg["nc"] == 6 and cfg["names"] == dict(enumerate(NAMES))
            and cfg["val"] == "images/val" and cfg.get("test") == "images/test",
            "Dataset YAML class mapping or split changed")
    train_root = str(cfg["path"]).replace("\\", "/").rstrip("/") + "/images/train/"
    loader_paths = loader.read_text(encoding="utf-8-sig").splitlines()
    require(loader_paths == [train_root + p for p in selected],
            "Absolute loader entries differ from selected training paths")
    require(PurePosixPath(str(cfg["train"]).replace("\\", "/")).name == loader.name,
            "Dataset YAML does not reference the selected manifest")

    counts = np.asarray([[int(r[n]) for n in NAMES] for r in im])
    require(np.all(counts >= 0) and tuple(counts.sum(axis=0)) == FULL
            and tuple(counts[:BUDGET].sum(axis=0)) == PILOT, "Historical class count mismatch")
    full_present = (counts > 0).sum(axis=0)
    for group in GROUPS:
        ix = selections[group]
        ann = counts[ix].sum(axis=0)
        present = (counts[ix] > 0).sum(axis=0)
        total, weak, other = int(ann.sum()), int(ann[:3].sum()), int(ann[3:].sum())
        empty = int((counts[ix].sum(axis=1) == 0).sum())
        sr = g[(group,)]
        for field, expected in {"images": BUDGET, "annotations": total, "weak_annotations": weak,
                                "other_annotations": other, "empty_label_images": empty,
                                "overlap_with_day20": len(set(ix) & set(selections[GROUPS[0]]))}.items():
            require(int(sr[field]) == expected, f"Summary mismatch: {group} / {field}")
        for field, expected in {"image_coverage_pct": 100*FRACTION,
                                "annotation_coverage_pct": pct(total, ANNOTATIONS),
                                "weak_coverage_pct": pct(weak, sum(FULL[:3])),
                                "other_coverage_pct": pct(other, sum(FULL[3:]))}.items():
            require(close(sr[field], expected), f"Summary percentage mismatch: {group} / {field}")
        feature_counts = {}
        for j,name in enumerate(NAMES):
            row = c[(group,str(j))]
            a, p, d, fp = int(ann[j]), int(present[j]), FULL[j], int(full_present[j])
            require(row["class"] == name and int(row["annotations"]) == a
                    and int(row["full_train_annotations"]) == d
                    and int(row["images_with_class"]) == p
                    and int(row["full_images_with_class"]) == fp
                    and close(row["annotation_coverage_pct"], pct(a,d))
                    and close(row["class_image_coverage_pct"], pct(p,fp))
                    and close(row["target_annotation_count"], d*FRACTION)
                    and int(row["annotation_delta_from_day20"]) == a-PILOT[j]
                    and close(row["annotation_coverage_delta_pp"], pct(a-PILOT[j],d)),
                    f"Class record mismatch: {group} / {name}")
            feature_counts[f"annotations:{name}"] = (a,d)
            feature_counts[f"images_with_class:{name}"] = (p,fp)
            for k,b in enumerate(BINS):
                r = z[(group,str(j),b)]
                bn, bd = int(r["annotations"]), int(r["full_train_bin_annotations"])
                require(r["class"] == name and r["geometry"] == ("area" if k < 2 else "short_side")
                        and 0 <= bn <= bd and pct_equal(r["coverage_pct"], bn, bd)
                        and bd == int(z[(GROUPS[0],str(j),b)]["full_train_bin_annotations"]),
                        f"Geometry record mismatch: {group} / {name} / {b}")
                if j < 3 and k in (0,2):
                    feature_counts[f"{'small' if k == 0 else 'thin'}:{name}"] = (bn,bd)
            for left,right in ((BINS[0],BINS[1]),(BINS[2],BINS[3])):
                pair = [z[(group,str(j),b)] for b in (left,right)]
                require(sum(int(r["annotations"]) for r in pair) == a
                        and sum(int(r["full_train_bin_annotations"]) for r in pair) == d,
                        f"Geometry bin totals mismatch: {group} / {name}")
        feature_counts["empty_label_images"] = (empty,int((counts.sum(axis=1)==0).sum()))
        score = 0.0
        for feature, weight in zip(FEATURES,WEIGHTS):
            row = f[(group,feature)]
            a,d = feature_counts[feature]
            t = d*FRACTION
            require((int(row["count"]),int(row["full_count"])) == (a,d)
                    and close(row["target"],t) and close(row["weight"],weight)
                    and pct_equal(row["coverage_pct"],a,d), f"Feature mismatch: {group} / {feature}")
            if d:
                score += weight*((a-t)/t)**2
        require(close(sr["objective_score"], score) and close(m["score_by_subset"][group],score),
                f"Objective score mismatch: {group}")
    require(float(g[(GROUPS[2],)]["objective_score"]) < float(g[(GROUPS[0],)]["objective_score"])
            and float(g[(GROUPS[2],)]["objective_score"]) <= float(g[(GROUPS[1],)]["objective_score"]),
            "Optimized objective did not improve")
    print("Verified: 3 subset, 18 class, 72 geometry, 57 objective and 2816 image-selection rows.")
    print("All three relative manifest SHA256 checks: match")
    print("Absolute loader file SHA256 and dataset YAML checks: match")
    print("Independent objective recalculation: match")
    return m,g,c,z


def make_fig(title, footer, cols=1, width=12.6, height=6.6):
    fig, axes = plt.subplots(1, cols, figsize=(width,height), squeeze=False)
    fig.text(.055,.96, "AutoInspect AI - "+title, fontsize=21, weight="bold", va="top")
    fig.text(.055,.898, "Day 24 | Train-only | 563 unique images per subset | Seed 42", fontsize=12, color="#5d6c7e")
    fig.text(.055,.032,footer,fontsize=10,color="#5d6c7e")
    fig.subplots_adjust(left=.09,right=.965,top=.77,bottom=.15,wspace=.26)
    return fig,axes.ravel()


def save(fig, out, name):
    fig.savefig(out/name,dpi=160,facecolor="white")
    plt.close(fig)
    print("Saved:",name)


def grouped(ax,data,labels,benchmark=True,ylabel="Coverage (%)",digits=2):
    x=np.arange(len(labels)); bw=.24
    for i,(vals,lab,color) in enumerate(zip(data,DISPLAY,COLORS)):
        bars=ax.bar(x+(i-1)*bw,vals,bw*.94,color=color,label=lab)
        labels_drawn=ax.bar_label(bars,fmt=f"%.{digits}f",fontsize=9,padding=3)
        if benchmark:
            for val, label in zip(vals,labels_drawn):
                if abs(val-100*FRACTION)<3:
                    label.set_bbox(dict(facecolor="white",edgecolor="none",pad=.35,alpha=.95))
    if benchmark:
        ax.axhline(100*FRACTION,color=NAVY,ls="--",lw=1.2,label="19.99% image fraction",zorder=1)
    ax.set_xticks(x,labels)
    ax.set_ylabel(ylabel); ax.set_ylim(0,max(max(map(float,v)) for v in data)*1.24+1)
    ax.grid(axis="y")


def top_legend(fig,ax,ncol=4):
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.855),ncol=ncol,fontsize=10)


def render(report,out):
    m,g,c,z=report
    # 1. Per-class annotation coverage.
    fig,(ax,)=make_fig("Class annotation coverage","Coverage = selected raw class annotations / full training class annotations. Not detection accuracy.")
    grouped(ax,[[float(c[(s,str(j))]["annotation_coverage_pct"]) for j in range(6)] for s in GROUPS],LABELS)
    top_legend(fig,ax); save(fig,out,"class_annotation_coverage.png")

    # 2. Per-class image presence.
    fig,(ax,)=make_fig("Class image coverage","An image may contain multiple classes; these are class-specific coverage ratios, not disjoint image shares.")
    grouped(ax,[[float(c[(s,str(j))]["class_image_coverage_pct"]) for j in range(6)] for s in GROUPS],LABELS)
    top_legend(fig,ax); save(fig,out,"class_image_coverage.png")

    # 3. Total annotations, stacked by weak/other.
    fig,(ax,)=make_fig("Annotation composition at the same image budget","Counts are raw annotation rows. Every subset contains exactly 563 images.")
    x=np.arange(3); w=[int(g[(s,)]["weak_annotations"]) for s in GROUPS]
    o=[int(g[(s,)]["other_annotations"]) for s in GROUPS]
    b1=ax.bar(x,w,.52,color=TEAL,label="Dent, scratch, crack"); b2=ax.bar(x,o,.52,bottom=w,color=SLATE,label="Other classes")
    ax.bar_label(b1,label_type="center",color="white",weight="bold"); ax.bar_label(b2,label_type="center",color=NAVY,weight="bold")
    for i,(a,b) in enumerate(zip(w,o)): ax.text(i,a+b+25,f"{a+b:,} total",ha="center",weight="bold")
    ax.set_xticks(x,DISPLAY); ax.set_ylabel("Annotation rows"); ax.set_ylim(0,max(a+b for a,b in zip(w,o))*1.18); ax.grid(axis="y")
    top_legend(fig,ax,2); save(fig,out,"annotation_composition.png")

    # 4. Weak-vs-other coverage.
    fig,(ax,)=make_fig("Weak vs other annotation coverage","Weak = dent, scratch, crack. Other = glass shatter, lamp broken, tire flat. Pooled raw annotation coverage.")
    grouped(ax,[[float(g[(s,)]["weak_coverage_pct"]),float(g[(s,)]["other_coverage_pct"])] for s in GROUPS],["Weak classes","Other classes"])
    top_legend(fig,ax); save(fig,out,"weak_vs_other_coverage.png")

    # 5. Geometry: weak classes only, separate overlapping bins.
    fig,axs=make_fig("Weak-class geometry coverage","Small and thin bins use nominal 480px projection and can overlap. They do not measure physical severity.",cols=2,width=14,height=6.8)
    for ax,b,title in zip(axs,(BINS[0],BINS[2]),("Small: area < 1,024 px²","Thin: shorter side < 16 px")):
        data=[[float(z[(s,str(j),b)]["coverage_pct"]) for j in range(3)] for s in GROUPS]
        grouped(ax,data,LABELS[:3],digits=1); ax.set_title(title,fontsize=13,weight="bold")
    ymax=max(ax.get_ylim()[1] for ax in axs)
    for ax in axs: ax.set_ylim(0,ymax)
    top_legend(fig,axs[0]); save(fig,out,"weak_class_geometry_coverage.png")

    # 6. Objective on log scale, strictly positive scores for actual experiment.
    fig,(ax,)=make_fig("Representation objective score","Weighted squared relative deviation from proportional targets; lower is better. Log scale. Not a model metric.")
    scores=[float(g[(s,)]["objective_score"]) for s in GROUPS]
    # If a future selection attains zero, use a linear scale instead.
    for i,(score,color) in enumerate(zip(scores,COLORS)):
        ax.scatter(i,score,s=180,color=color,zorder=4)
        ax.annotate(f"{score:.6f}",(i,score),xytext=(0,12),textcoords="offset points",
                    ha="center",weight="bold")
    if min(scores)>0:
        ax.set_yscale("log"); ax.set_ylim(min(scores)/3,max(scores)*3)
    else: ax.set_ylim(0,max(scores)*1.25+0.01)
    ax.set_xlim(-.5,2.5)
    ax.set_xticks(np.arange(3),DISPLAY); ax.set_ylabel("Objective score"); ax.grid(axis="y",which="major")
    save(fig,out,"representation_objective.png")

    # 7. Image overlap, not duplicates inside a subset.
    fig,(ax,)=make_fig("Image overlap with Day 20","Each bar contains 563 unique training images. Shared means also present in the original Day 20 candidate manifest.")
    ov=[int(g[(s,)]["overlap_with_day20"]) for s in GROUPS]; new=[BUDGET-v for v in ov]; x=np.arange(3)
    b1=ax.bar(x,ov,.5,color=SLATE,label="Shared with Day 20")
    b2=ax.bar(x,new,.5,bottom=ov,color=TEAL,label="Not in Day 20")
    ax.bar_label(b1,label_type="center",weight="bold",color=NAVY)
    ax.bar_label(b2,labels=[str(v) if v else "" for v in new],label_type="center",weight="bold",color="white")
    ax.set_xticks(x,DISPLAY); ax.set_ylabel("Unique training images"); ax.set_ylim(0,650); ax.grid(axis="y")
    top_legend(fig,ax,2); save(fig,out,"subset_image_overlap.png")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report-dir",type=Path,default=DEFAULT)
    p.add_argument("--output-dir",type=Path,help="Override charts output directory")
    p.add_argument("--dry-run",action="store_true",help="Verify reports without writing charts")
    a=p.parse_args()
    print("===== AUTOINSPECT AI - DAY 24 VISUALIZATION =====")
    data=validate(a.report_dir)
    m,g,c,z=data
    print("\n===== SUBSET COMPARISON =====")
    for group in GROUPS:
        r=g[(group,)]
        print(f"{group:<18} | {r['images']} images | {r['annotations']} annotations | "
              f"Weak {float(r['weak_coverage_pct']):.2f}% | Other {float(r['other_coverage_pct']):.2f}% | "
              f"Score {float(r['objective_score']):.6f}")
    if a.dry_run:
        print("Dry run completed successfully! No charts created.")
        return
    out=a.output_dir or a.report_dir/"charts"
    require(not out.exists(),f"Chart directory already exists: {out}. Preserve or rename it before rerunning.")
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix=".day24_charts_",dir=out.parent))
    try:
        render(data,temp)
        require(len(list(temp.glob("*.png")))==7,"Expected seven charts")
        require(not out.exists(),f"Output appeared during rendering: {out}")
        temp.rename(out)
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True)
        raise
    print("Charts saved to:",out)
    print("Day 24 class-aware subset visualization completed successfully!")


if __name__=="__main__":
    main()
