"""Day 29: verify saved crack-focused subset reports and generate eight charts.

Read-only access to reports and manifests; no dataset scan, label changes,
model training or inference. If the geometry CSV alone is absent, recompute
the identical geometry table from the verified image_selection.csv in memory.
Do not silently repair or overwrite source reports.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import argparse
import csv
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import create_crack_focused_subset as selection

RUN = selection.OUTPUT
OUTPUT = RUN / "charts"
NAMES, STRATA = selection.NAMES, selection.STRATA
GROUPS = ("day20", "day24", "day29")
LABELS = ("Day 20 sorted", "Day 24 class-aware", "Day 29 crack-focused")
CLASS_LABELS = ("Dent", "Scratch", "Crack", "Glass\nshatter", "Lamp\nbroken", "Tire flat")
GEOMETRY_LABELS = ("Small and thin", "Small only", "Thin only", "Neither")
COLORS = ("#94a9bc", "#527eac", "#159b95")
INK, GRAY, GRID, TEAL, AMBER = "#18324c", "#607387", "#dbe4ec", COLORS[2], "#d78c40"
TARGET_DIGEST = "6e76998f55e0b4829dff2e7a78d2181037280d9077da7902a84eff0917efb4c7"
ACHIEVED = (361, 512, 228, 95, 99, 45, 70, 30, 3, 125)
SUBTITLE = "Day 29 | Same budget: 563 unique training images per subset"
FILES = (
    "class_annotation_coverage.png", "class_image_coverage.png",
    "crack_subset_coverage.png", "crack_geometry_coverage.png",
    "annotation_composition.png", "annotation_change_vs_day24.png",
    "optimization_objective.png", "subset_image_overlap.png",
)
require = selection.require


def read_csv(path):
    require(path.is_file(), f"Missing report: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"Invalid header: {path}")
        rows = list(reader)
    require(bool(rows) and all(None not in row and None not in row.values() for row in rows),
            f"Malformed or empty CSV: {path}")
    return rows


def compare_csv(path, expected):
    actual = read_csv(path)
    normalized = [{k: "" if v is None else str(v) for k, v in r.items()} for r in expected]
    require(actual == normalized, f"Report differs from recomputed image-selection data: {path.name}")


def load_reports(run=RUN):
    settings = json.loads((run / "experiment_settings.json").read_text(encoding="utf-8-sig"))
    expected = {
        "day": 29, "split": "train", "full_images": 2816, "selected_images": 563,
        "full_annotations": 6211, "selected_annotations": 1340,
        "source_training_label_digest_sha256": selection.LABEL_DIGEST,
        "day20_manifest_sha256": selection.DAY20_DIGEST,
        "day24_manifest_sha256": selection.DAY24_DIGEST,
        "day24_loader_file_sha256": selection.DAY24_LOADER_DIGEST,
        "selected_manifest_sha256": TARGET_DIGEST, "loader_manifest_verified": True,
        "achieved_counts": list(ACHIEVED), "crack_target": 228, "crack_target_met": True,
        "feature_order": list(selection.FEATURES), "projected_size": 480,
        "small_area_threshold": 1024, "thin_side_threshold": 16,
        "geometry_targets": dict(zip(STRATA, selection.GEOMETRY_TARGET)),
        "noncrack_coverage_bounds": [.18, .22],
        "recommended_training_fraction": 1.0,
        "training_labels_modified": False, "review_decisions_used_for_selection": False,
        "validation_test_images_scanned": False, "training_or_inference_performed": False,
        "seed": 29, "proposals_evaluated": 200000, "accepted_swaps": 36,
    }
    for key, value in expected.items():
        require(settings.get(key) == value, f"Unexpected setting: {key}")
    require(selection.file_hash(run / "train_crack_focused.txt") ==
            settings["selected_loader_file_sha256"], "Day 29 loader manifest hash differs")

    rows = read_csv(run / "image_selection.csv")
    names = [r["image"] for r in rows]
    require(len(names) == len(set(names)) == 2816, "Original training image identities differ")
    require(all(Path(n).name == n and not Path(n).is_absolute() for n in names),
            "Unexpected relative training image paths")
    features = np.array([[int(r[k]) for k in selection.FEATURES] for r in rows], dtype=np.int64)
    require(np.all(features >= 0), "Negative counts in image selection")
    require(np.array_equal(features[:, :6].sum(axis=1), [int(r["annotations"]) for r in rows]),
            "Image annotation totals do not reconcile")
    require(np.array_equal(features[:, 2], features[:, 6:].sum(axis=1)),
            "Crack strata do not reconcile")
    meta = [tuple(int(r[k]) for k in ("width", "height", "exif_orientation")) for r in rows]
    groups = {"full_train": np.arange(len(rows))}
    for group in GROUPS:
        members = np.array([int(r[group]) for r in rows])
        require(np.all(np.isin(members, (0, 1))), f"Invalid membership indicator: {group}")
        groups[group] = np.flatnonzero(members)
        require(len(groups[group]) == 563, f"Wrong subset size: {group}")
    require(np.array_equal(groups["day20"], np.arange(563)), "Day 20 first-N selection differs")
    require(selection.names_hash(names[:563]) == selection.DAY20_DIGEST, "Day 20 image order differs")
    aware = selection.read_lines(selection.DAY24 / "selected_images_relative.txt")
    require(len(aware) == len(set(aware)) == 563 and
            selection.names_hash(aware) == selection.DAY24_DIGEST and
            set(aware) == {names[i] for i in groups["day24"]}, "Day 24 manifest mismatch")
    selected = selection.read_lines(run / "selected_images_relative.txt")
    require(selected == [names[i] for i in groups["day29"]] and
            selection.names_hash(selected) == TARGET_DIGEST, "Day 29 relative manifest mismatch")
    loader = [Path(n) for n in selection.read_lines(run / "train_crack_focused.txt")]
    require(len(loader) == len(set(loader)) == 563 and all(p.is_absolute() for p in loader),
            "Day 29 loader paths invalid")
    require([p.name for p in loader] == selected, "Day 29 loader names do not match relative list")
    require(len({p.parent for p in loader}) == 1 and loader[0].parent.name == "train"
            and loader[0].parent.parent.name == "images", "Day 29 loader paths are not in train")
    for group, count in zip(groups, (selection.FULL, selection.BASE, selection.AWARE, ACHIEVED)):
        require(tuple(features[groups[group]].sum(axis=0)) == count,
                f"Class or geometry count mismatch: {group}")
    summaries, classes, geometry, image_rows, overlaps = selection.reports(features, groups, names, meta)
    for filename, expected_rows in (
        ("subset_summary.csv", summaries), ("class_coverage.csv", classes),
        ("image_selection.csv", image_rows), ("subset_overlap.csv", overlaps),
    ):
        compare_csv(run / filename, expected_rows)
    geo_path = run / "crack_geometry_coverage.csv"
    if geo_path.is_file():
        compare_csv(geo_path, geometry)
        print("Crack geometry coverage CSV: reconciled.")
    else:
        print("WARNING: crack_geometry_coverage.csv is missing. "
              "Recomputed from the validated image-selection table; no source file written.")
    require([s["crack_images"] for s in summaries] == [434, 75, 86, 114],
            "Crack-containing image counts differ")
    require([s["small_or_thin_cracks"] for s in summaries] == [268, 47, 54, 103],
            "Small-or-thin crack counts differ")
    trace = read_csv(run / "optimization_trace.csv")
    op = np.array([float(r["objective"]) for r in trace])
    proposals = np.array([int(r["proposals_evaluated"]) for r in trace])
    swaps = np.array([int(r["accepted_swaps"]) for r in trace])
    crack = np.array([int(r["crack_annotations"]) for r in trace])
    smallthin = np.array([int(r["small_or_thin_cracks"]) for r in trace])
    require(np.all(np.isfinite(op)) and np.all(op >= 0) and np.all(np.diff(op) <= 1e-12)
            and np.all(np.diff(proposals) > 0) and np.all(np.isin(np.diff(swaps), (0, 1))),
            "Optimization trace is inconsistent")
    require(proposals[0] == swaps[0] == 0 and proposals[-1] == 200000 and swaps[-1] == 36
            and crack[0] == 130 and crack[-1] == 228 and smallthin[0] == 54 and smallthin[-1] == 103
            and math.isclose(op[0], settings["initial_objective"], abs_tol=1e-12)
            and math.isclose(op[-1], settings["final_objective"], abs_tol=1e-12),
            "Optimization trace endpoints do not match settings")
    target, _, _, _, weights = selection.optimization_spec(features.sum(axis=0),
                        features[groups["day24"]].sum(axis=0))
    for idx, group in ((0, "day24"), (-1, "day29")):
        count = features[groups[group]].sum(axis=0)
        objective = float(np.sum(weights*((count-target)/np.maximum(target,1))**2))
        require(math.isclose(op[idx], objective, abs_tol=1e-12), "Objective does not reconcile")
    print("Day 20, Day 24 and Day 29 manifests, reports and optimization endpoints: verified.")
    return summaries, classes, geometry, overlaps, trace


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11.5, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def header(title, note, *, left=.1, right=.96, bottom=.19, top=.77):
    import textwrap
    fig, ax = plt.subplots(figsize=(12, 6.8))
    fig.suptitle("AutoInspect AI - " + title, x=.045, y=.957,
                 ha="left", weight="bold", fontsize=19.5)
    fig.text(.045, .88, SUBTITLE, color=GRAY, fontsize=11)
    fig.text(.045, .04, textwrap.fill(note, 125), color=GRAY,
             fontsize=9.5, va="bottom", linespacing=1.3)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    return fig, ax


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=.8)


def save(fig, target, name):
    fig.savefig(target / name, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved: {name}")


def grouped(ax, values, categories, *, ylabel, decimals=1, reference=None):
    x = np.arange(len(categories))
    width = .24
    for i, (label, color, val) in enumerate(zip(LABELS, COLORS, values)):
        bars = ax.bar(x+(i-1)*width, val, width*.94, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.{decimals}f}%" for v in val],
                     padding=3, fontsize=8.5)
    if reference is not None:
        ax.axhline(reference, color=INK, linestyle="--", linewidth=1.25,
                   label=f"{reference:.2f}% image budget", zorder=1)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, categories)
    ax.set_ylim(0, max(max(v) for v in values)*1.22+1)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.015), ncol=4,
              fontsize=9, frameon=False)
    grid(ax)


def render(target, summaries, classes, geometry, overlaps, trace):
    setup()
    class_index = {(r["group"], r["class_id"]): r for r in classes}
    geo_index = {(r["group"], r["geometry_stratum"]): r for r in geometry}
    summary = {s["group"]: s for s in summaries}

    fig, ax = header("Class annotation coverage",
        "Original training class totals are denominators. Day 29 preserves all five noncrack "
        "raw annotation counts from Day 24 while increasing crack coverage. Coverage is not model recall.")
    values = [[class_index[g,c]["class_annotation_coverage_pct"] for c in range(6)] for g in GROUPS]
    grouped(ax, values, CLASS_LABELS, ylabel="Coverage of full class annotations (%)",
            reference=100*563/2816)
    save(fig,target,FILES[0])

    fig, ax = header("Class image coverage",
        "Images containing a class divided by all original training images containing that class. "
        "An image may belong to more than one damage category.")
    values = [[class_index[g,c]["class_image_coverage_pct"] for c in range(6)] for g in GROUPS]
    grouped(ax, values, CLASS_LABELS, ylabel="Coverage of full class images (%)",
            reference=100*563/2816)
    save(fig,target,FILES[1])

    fig, ax = header("Crack coverage at the same image budget",
        "Image coverage uses 434 crack-containing training images; annotation coverage uses 651 crack labels. "
        "Neither quantity is detector recall or accuracy.")
    vals = [[summary[g]["crack_image_coverage_pct"], summary[g]["crack_annotation_coverage_pct"]]
            for g in GROUPS]
    grouped(ax, vals, ("Crack-containing images", "Crack annotations"),
            ylabel="Coverage of original training (%)", decimals=2, reference=100*563/2816)
    save(fig,target,FILES[2])

    fig, ax = header("Crack geometry coverage",
        "Nominal 480px projection: small = area below 1,024 px²; thin = shorter side below 16 px. "
        "Strata are exclusive; thin-only has just 9 original annotations.")
    vals = [[geo_index[g,s]["stratum_coverage_pct"] for s in STRATA] for g in GROUPS]
    x = np.arange(4); width = .24
    for i, (g, color, label) in enumerate(zip(GROUPS, COLORS, LABELS)):
        bars = ax.bar(x+(i-1)*width, vals[i], width*.93, label=label, color=color)
        ax.bar_label(bars, labels=[f"{geo_index[g,s]['crack_annotations']}/{geo_index[g,s]['full_train_stratum_annotations']}\n{v:.1f}%"
                                    for s,v in zip(STRATA,vals[i])], fontsize=8.5, padding=3)
    ax.set_xticks(x, GEOMETRY_LABELS)
    ax.set_ylabel("Coverage within original training stratum (%)")
    ax.set_ylim(0, 52)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1.015), ncol=3, frameon=False)
    grid(ax); save(fig,target,FILES[3])

    fig, ax = header("Training annotation composition",
        "All subsets contain 563 unique images. Total raw annotations differ because whole images, "
        "including every original label, are retained.")
    x = np.arange(3); bottom = np.zeros(3)
    palette = ("#7192b3", "#a9b8c8", TEAL, "#d4b37d", "#8e83a8", "#bdc9d2")
    for c,color in enumerate(palette):
        counts = np.array([class_index[g,c]["annotations"] for g in GROUPS])
        bars = ax.bar(x, counts, .55, bottom=bottom, color=color,
                      label=NAMES[c].title())
        ax.bar_label(bars, labels=[str(v) if v>=75 else "" for v in counts],
                     label_type="center", fontsize=10, color=INK if c!=2 else "white",
                     weight="bold" if c==2 else "normal")
        bottom += counts
    for i,n in enumerate(bottom):
        ax.text(i,n+20,f"{int(n):,} labels",ha="center",weight="bold")
    ax.set_xticks(x,LABELS)
    ax.set_ylabel("Raw training annotations")
    ax.set_ylim(0,max(bottom)*1.12)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1.015), ncol=6,
              fontsize=9, frameon=False)
    grid(ax); save(fig,target,FILES[4])

    fig, ax = header("Annotation change from Day 24 to Day 29",
        "Same image budget. The candidate adds 98 crack labels; all five other class counts "
        "are unchanged. Individual selected images and bounding box distributions can still differ.",
        left=.18)
    changes=[class_index["day29",c]["annotations"]-class_index["day24",c]["annotations"]
             for c in range(6)]
    y=np.arange(6)
    bars=ax.barh(y,changes,color=[TEAL if c==2 else COLORS[0] for c in range(6)],height=.6)
    ax.set_yticks(y,[n.title() for n in NAMES]); ax.invert_yaxis()
    ax.set_xlim(0,max(changes)*1.25)
    for b,v in zip(bars,changes):
        ax.text(v+2,b.get_y()+b.get_height()/2,f"{v:+d}" if v else "0",va="center",weight="bold")
    ax.set_xlabel("Change in raw annotation count")
    grid(ax,"x"); save(fig,target,FILES[5])

    fig, ax = header("Optimization objective",
        "Seed 29; 200,000 sampled swap proposals; 36 accepted swaps. Objective is weighted squared "
        "relative count error, not model loss or accuracy. The heuristic does not prove global optimality.")
    x=np.array([int(r["proposals_evaluated"]) for r in trace])
    error=np.array([float(r["objective"]) for r in trace])
    floor=1e-12
    ax.step(x,np.maximum(error,floor),where="post",color=TEAL,linewidth=2.4)
    ax.scatter([x[0],x[-1]],np.maximum([error[0],error[-1]],floor),color=TEAL,zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("Swap proposals evaluated")
    ax.set_ylabel("Weighted count error (log scale)")
    ax.annotate(f"Start: {error[0]:.6f}",(x[0],max(error[0],floor)),
                xytext=(12,-16),textcoords="offset points",fontsize=10)
    ax.annotate(f"Final: {error[-1]:.6f}",(x[-1],max(error[-1],floor)),
                xytext=(-8,13),ha="right",textcoords="offset points",fontsize=10)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
    grid(ax); save(fig,target,FILES[6])

    fig, ax = header("Training subset image overlap",
        "Each bar represents one pair of 563-image subsets. Shared images and the two exclusive "
        "sets partition their union. Jaccard = shared / union.",left=.2)
    pairs=["Day 20 / Day 24","Day 20 / Day 29","Day 24 / Day 29"]
    shared=np.array([r["shared_images"] for r in overlaps])
    onlya=np.array([r["only_a"] for r in overlaps]); onlyb=np.array([r["only_b"] for r in overlaps])
    y=np.arange(3); start=np.zeros(3)
    for val,color,label in [(onlya,COLORS[0],"First subset only"),(shared,TEAL,"Shared"),
                            (onlyb,COLORS[1],"Second subset only")]:
        bars=ax.barh(y,val,left=start,color=color,height=.52,label=label)
        ax.bar_label(bars,labels=[str(v) if v>=25 else "" for v in val],
                     label_type="center",fontsize=11,color="white" if label!="First subset only" else INK)
        start+=val
    for i,r in enumerate(overlaps):
        ax.text(start[i]+15,i,f"Jaccard {r['jaccard_pct']:.1f}%",va="center",fontsize=10)
    ax.set_yticks(y,pairs); ax.invert_yaxis()
    ax.set_xlim(0,max(start)*1.27); ax.set_xlabel("Unique images in pairwise union")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.015),ncol=3,frameon=False)
    grid(ax,"x"); save(fig,target,FILES[7])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run",action="store_true",help="Verify existing reports without saving charts")
    args=p.parse_args()
    print("===== AUTOINSPECT AI - DAY 29 STATISTICAL VISUALIZATION =====")
    results=load_reports()
    if args.dry_run:
        print("Dry run completed successfully. No charts created; no source reports changed.")
        return
    require(not OUTPUT.exists(),f"Charts already exist: {OUTPUT}; preserve prior result")
    stage=Path(tempfile.mkdtemp(prefix=".charts_",dir=RUN))
    try:
        render(stage,*results)
        require(set(p.name for p in stage.iterdir())==set(FILES),"Unexpected chart files")
        require(not OUTPUT.exists(),"Chart directory appeared; refusing overwrite")
        stage.rename(OUTPUT)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"Generated {len(FILES)} charts: {OUTPUT}")
    print("Day 29 visualization completed successfully. No source reports or labels changed.")


if __name__=="__main__":
    main()
