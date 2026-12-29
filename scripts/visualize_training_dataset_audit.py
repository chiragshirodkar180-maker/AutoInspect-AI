"""Day 23: visualize the verified training-only dataset audit (no model execution)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data/processed/evaluation/day23_training_dataset_audit"
NAMES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
LABELS = ("Dent", "Scratch", "Crack", "Glass\nshatter", "Lamp\nbroken", "Tire\nflat")
GROUPS = ("full_train", "pilot_subset", "not_selected")
NAVY, TEAL, SLATE, ORANGE, GRID = "#193349", "#13a89e", "#8ca1b6", "#d48640", "#dce3e9"
COLORS = ("#147c98", "#13a89e", "#d48640", "#697e97", "#7958a5", "#a75365")
plt.rcParams.update({"font.size": 12, "text.color": NAVY, "axes.labelcolor": NAVY,
                     "axes.titlecolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": .8, "legend.frameon": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def unique_index(rows, keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    require(len(result) == len(rows), f"Duplicate report rows for {keys}")
    return result


def close(a, b):
    return abs(float(a) - float(b)) < 1e-5


def validate(report):
    meta = json.loads((report / "experiment_settings.json").read_text(encoding="utf-8-sig"))
    require(meta.get("day") == 23 and meta.get("dataset_split") == "train"
            and meta.get("no_training") is True and meta.get("no_inference") is True
            and meta.get("validation_or_test_scanned") is False,
            "Not a Day 23 training-only audit")
    require(meta["full_images"] == 2816 and meta["selected_images"] == 563
            and meta["full_annotation_rows"] == 6211
            and meta["fraction"] == .2 and meta["imgsz"] == 480
            and meta["small_area_boundary_px2"] == 1024
            and meta["thin_short_side_boundary_px"] == 16
            and tuple(meta["class_names"]) == NAMES, "Unexpected audit settings")

    gr = unique_index(read_csv(report / "group_summary.csv"), ("group",))
    cov = unique_index(read_csv(report / "class_coverage.csv"), ("group", "class_id"))
    geom = unique_index(read_csv(report / "size_distribution.csv"), ("group", "class_id", "bin"))
    manifest = read_csv(report / "image_manifest.csv")
    annotations = read_csv(report / "annotation_geometry.csv")
    require(len(gr) == 3 and len(cov) == 18 and len(geom) == 72
            and len(manifest) == 2816 and len(annotations) == 6211, "Unexpected report row counts")
    require([int(r["order"]) for r in manifest] == list(range(1, 2817)),
            "Manifest order is not contiguous")
    by_image = {r["image"]: r for r in manifest}
    require(len(by_image) == len(manifest), "Duplicate image in manifest")
    require(all(r["group"] == ("pilot_subset" if i < 563 else "not_selected")
                for i, r in enumerate(manifest)), "Manifest selection does not match first 563 images")
    digest = hashlib.sha256("\n".join(r["image"] for r in manifest[:563]).encode()).hexdigest()
    require(digest == meta["selected_manifest_sha256"], "Selected manifest SHA256 mismatch")
    counts, bins, per_image, unique = Counter(), Counter(), Counter(), set()
    for a in annotations:
        group, image, c = a["group"], a["image"], int(a["class_id"])
        require(image in by_image and by_image[image]["group"] == group and 0 <= c < 6
                and a["class"] == NAMES[c], "Annotation/manifest class or group mismatch")
        key = (image, a["annotation_index"])
        require(key not in unique, "Duplicate annotation key")
        unique.add(key)
        per_image[image, c] += 1
        require(a["small"] in ("0", "1") and a["thin"] in ("0", "1"), "Invalid geometry flag")
        for g in ("full_train", group):
            counts[g, c] += 1
            area = "area < 1024" if a["small"] == "1" else "area >= 1024"
            side = "short side < 16" if a["thin"] == "1" else "short side >= 16"
            bins[g, c, area] += 1
            bins[g, c, side] += 1
    for r in manifest:
        require(sum(int(r[name]) for name in NAMES) == int(r["annotations"])
                and all(per_image[r["image"], c] == int(r[name]) for c, name in enumerate(NAMES)),
                f"Manifest annotation counts differ: {r['image']}")
    group_images = {g: [r for r in manifest if g == "full_train" or r["group"] == g] for g in GROUPS}
    for g in GROUPS:
        im = group_images[g]
        total = sum(counts[g, c] for c in range(6))
        require(int(gr[g,]["images"]) == len(im) and int(gr[g,]["annotations"]) == total
                and int(gr[g,]["weak_annotations"]) == sum(counts[g, c] for c in range(3)),
                f"Group summary mismatch: {g}")
        for c in range(6):
            row = cov[g, str(c)]
            full_count = counts["full_train", c]
            count = counts[g, c]
            present = sum(int(r[NAMES[c]]) > 0 for r in im)
            full_present = sum(int(r[NAMES[c]]) > 0 for r in manifest)
            require(row["class"] == NAMES[c] and int(row["annotations"]) == count
                    and int(row["images_with_class"]) == present
                    and int(row["images"]) == len(im)
                    and close(row["annotation_share_pct"], 100 * count / total)
                    and close(row["class_annotation_coverage_pct"], 100 * count / full_count)
                    and close(row["class_image_coverage_pct"], 100 * present / full_present),
                    f"Class coverage mismatch: {g}, {NAMES[c]}")
            for b in ("area < 1024", "area >= 1024", "short side < 16", "short side >= 16"):
                row = geom[g, str(c), b]
                n, whole = bins[g, c, b], bins["full_train", c, b]
                require(row["class"] == NAMES[c] and int(row["annotations"]) == n
                        and int(row["class_annotations"]) == count
                        and int(row["full_train_bin_annotations"]) == whole
                        and ((whole and close(row["bin_coverage_pct"], 100 * n / whole))
                             or (not whole and row["bin_coverage_pct"] == "")),
                        f"Geometry mismatch: {g}, {NAMES[c]}, {b}")
    print("Verified: 3 group, 18 class, 72 size, 2816 image and 6211 annotation rows.")
    print("Selected manifest SHA256 check: match")
    return meta, gr, cov, geom, manifest


def figure(title, footer, width=12.8, height=7.0):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.text(.055, .949, f"AutoInspect AI - {title}", fontsize=22, fontweight="bold", va="top")
    fig.text(.055, .889, "Day 23 | Training split only | 2,816 images | 563 selected | 480px nominal geometry",
             fontsize=12, color="#627386", va="top")
    fig.text(.055, .037, footer, fontsize=10.4, color="#627386", va="bottom", wrap=True)
    fig.subplots_adjust(left=.08, right=.965, top=.79, bottom=.19)
    return fig, ax


def save(fig, output, filename):
    fig.savefig(output / filename, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved: {filename}")


def bar_labels(ax, bars, fmt="{:.2f}", offset=0.6, fontsize=10):
    for bar in bars:
        val = bar.get_height()
        if np.isfinite(val):
            ax.text(bar.get_x() + bar.get_width()/2, val + offset, fmt.format(val),
                    ha="center", va="bottom", fontsize=fontsize, zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.5, alpha=.92))


def vals(cov, group, key):
    return np.array([float(cov[group, str(c)][key]) for c in range(6)])


def chart_coverage(cov, out, benchmark):
    fig, ax = figure("Class annotation coverage",
                     "Coverage = selected annotation rows / full training annotation rows for each class. Dashed line = actual image fraction.")
    v = vals(cov, "pilot_subset", "class_annotation_coverage_pct")
    b = ax.bar(LABELS, v, color=[ORANGE if a < benchmark else TEAL for a in v], width=.65)
    bar_labels(ax, b, "{:.2f}%")
    ax.axhline(benchmark, color=NAVY, linestyle="--", linewidth=1.5, label=f"Image coverage: {benchmark:.2f}%")
    ax.set_ylim(0, 54); ax.set_ylabel("Class annotation coverage (%)"); ax.legend(loc="upper left")
    save(fig, out, "class_annotation_coverage.png")


def chart_counts(cov, out):
    fig, ax = figure("Selected vs unselected class annotations",
                     "Selected and unselected bars sum to the original training split; raw annotation rows, not augmented targets.")
    full = vals(cov, "full_train", "annotations")
    pilot = vals(cov, "pilot_subset", "annotations")
    remaining = full - pilot
    b = ax.bar(LABELS, pilot, color=TEAL, label="Selected")
    ax.bar(LABELS, remaining, bottom=pilot, color=SLATE, label="Unselected")
    for i, (s, f) in enumerate(zip(pilot, full)):
        ax.text(i, s + (f - s) * .02 + 25, f"{int(s):,} selected", ha="center", fontsize=10,
                color=NAVY, fontweight="bold")
        ax.text(i, f + 35, f"{int(f):,}", ha="center", fontsize=11)
    ax.set_ylim(0, max(full)*1.23); ax.set_ylabel("Annotation rows"); ax.legend()
    save(fig, out, "selected_vs_unselected_annotations.png")


def chart_share(cov, out):
    fig, ax = figure("Class mix: full training vs pilot subset",
                     "Share = class annotation rows / all annotation rows in that group. Shares sum to 100% within each group.")
    x = np.arange(6); w = .36
    b1 = ax.bar(x-w/2, vals(cov, "full_train", "annotation_share_pct"), w, color=SLATE, label="Full training")
    b2 = ax.bar(x+w/2, vals(cov, "pilot_subset", "annotation_share_pct"), w, color=TEAL, label="Pilot subset")
    bar_labels(ax, b1, "{:.1f}%"); bar_labels(ax, b2, "{:.1f}%")
    ax.set_xticks(x, LABELS); ax.set_ylim(0, 50); ax.set_ylabel("Annotation composition (%)"); ax.legend()
    save(fig, out, "class_annotation_composition.png")


def chart_image_coverage(cov, out, benchmark):
    fig, ax = figure("Image and annotation coverage by class",
                     "Image coverage counts images containing each class; one image can contain multiple classes. Annotation coverage counts boxes.")
    x = np.arange(6); w = .36
    b1 = ax.bar(x-w/2, vals(cov, "pilot_subset", "class_image_coverage_pct"), w, color=SLATE, label="Images containing class")
    b2 = ax.bar(x+w/2, vals(cov, "pilot_subset", "class_annotation_coverage_pct"), w, color=TEAL, label="Annotations")
    bar_labels(ax, b1, "{:.1f}%"); bar_labels(ax, b2, "{:.1f}%")
    ax.axhline(benchmark, color=NAVY, linestyle="--", label=f"Image fraction: {benchmark:.2f}%")
    ax.set_xticks(x, LABELS); ax.set_ylim(0, 55); ax.set_ylabel("Coverage of full training class (%)")
    ax.legend(loc="upper left", ncol=2)
    save(fig, out, "class_image_and_annotation_coverage.png")


def chart_geometry(geom, out, benchmark):
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 7.2), sharey=True)
    fig.text(.055,.95,"AutoInspect AI - Weak-class geometry coverage", fontsize=22, fontweight="bold", va="top")
    fig.text(.055,.892,"Day 23 | Pilot subset vs original training split | 480px nominal projection",fontsize=13,color="#627386")
    for ax, title, bins, names in zip(axs, ("Projected box area", "Projected shorter side"),
                                    (("area < 1024","area >= 1024"),("short side < 16","short side >= 16")),
                                    (("Small (< 1,024 px²)","Other (≥ 1,024 px²)"),("Thin (< 16 px)","Other (≥ 16 px)"))):
        x = np.arange(3); w=.36
        for j,(b,label) in enumerate(zip(bins,names)):
            rows=[geom["pilot_subset",str(c),b] for c in range(3)]
            v=[float(r["bin_coverage_pct"]) if r["bin_coverage_pct"] else np.nan for r in rows]
            bars=ax.bar(x+(j-.5)*w,v,w,color=(ORANGE,TEAL)[j],label=label)
            for rect, r, height in zip(bars,rows,v):
                if np.isfinite(height):
                    ax.text(rect.get_x()+rect.get_width()/2,height+.8,
                            f"{r['annotations']}/{r['full_train_bin_annotations']}\n({height:.1f}%)",
                            ha="center",fontsize=9,zorder=6,
                            bbox=dict(facecolor="white",edgecolor="none",pad=.4,alpha=.94))
        ax.axhline(benchmark, color=NAVY, linestyle="--", linewidth=1.3)
        ax.set_title(title,fontweight="bold",pad=12)
        ax.set_xticks(x,LABELS[:3]); ax.set_ylim(0,45); ax.legend(loc="upper center",fontsize=10)
    axs[0].set_ylabel("Coverage of full training geometry bin (%)")
    fig.text(.055,.037,"Area and shorter-side bins are separate and can overlap. Dashed line = overall image fraction; not physical damage size.",
             fontsize=10.4,color="#627386")
    fig.subplots_adjust(left=.08,right=.97,top=.76,bottom=.17,wspace=.12)
    save(fig,out,"weak_class_geometry_coverage.png")


def chart_pooled(gr, out):
    fig,ax=figure("Weak vs other class representation",
                  "Weak = dent, scratch, crack. Other = glass shatter, lamp broken, tire flat. Pooled annotation rows, not per-image rates.")
    full=gr["full_train",]; pilot=gr["pilot_subset",]
    full_weak=int(full["weak_annotations"]); pilot_weak=int(pilot["weak_annotations"])
    full_other=int(full["annotations"])-full_weak; pilot_other=int(pilot["annotations"])-pilot_weak
    v=[100*pilot_weak/full_weak,100*pilot_other/full_other]
    b=ax.bar(["Weak classes","Other classes"],v,width=.5,color=[ORANGE,TEAL])
    for i,(n,d,p) in enumerate(zip((pilot_weak,pilot_other),(full_weak,full_other),v)):
        ax.text(i,p+.8,f"{n:,}/{d:,} ({p:.2f}%)",ha="center",fontsize=13)
    ax.axhline(100*563/2816,color=NAVY,linestyle="--",label="Image coverage: 19.99%")
    ax.set_ylim(0,42); ax.set_ylabel("Pooled annotation coverage (%)"); ax.legend()
    save(fig,out,"weak_vs_other_annotation_coverage.png")


def chart_order(manifest, out, benchmark):
    fig,ax=figure("Annotation accumulation in sorted image order",
                  "Lines show cumulative fraction of full class annotations. Shaded area = first 563 sorted images. Descriptive, not causal.")
    x=np.arange(len(manifest)+1)*100/len(manifest)
    for c,name in enumerate(NAMES):
        a=np.array([int(r[name]) for r in manifest])
        y=np.r_[0,np.cumsum(a)]*100/a.sum()
        ax.plot(x,y,color=COLORS[c],linewidth=2,label=LABELS[c].replace("\n"," "))
        ax.scatter(x[563],y[563],color=COLORS[c],s=35,zorder=5)
    ax.axvspan(0,benchmark,color="#d7e8eb",alpha=.6,zorder=0)
    ax.axvline(benchmark,color=NAVY,linestyle="--",label="Pilot boundary")
    ax.plot([0,100],[0,100],color="#8493a0",linestyle=":",label="Proportional accumulation")
    ax.set_xlim(0,100); ax.set_ylim(0,103)
    ax.set_xlabel("Cumulative sorted training images (%)"); ax.set_ylabel("Cumulative class annotations (%)")
    ax.legend(loc="lower right",ncol=2,fontsize=10)
    save(fig,out,"sorted_order_annotation_accumulation.png")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT, help="Day 23 audit report directory")
    parser.add_argument("--dry-run", action="store_true", help="Verify reports without producing charts")
    args=parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 23 VISUALIZATION =====")
    meta,gr,cov,geom,manifest=validate(args.report_dir)
    print("\n===== COVERAGE FINDINGS =====")
    for c,name in enumerate(NAMES):
        r=cov["pilot_subset",str(c)]
        print(f"{name:<14} | {r['annotations']}/{cov['full_train',str(c)]['annotations']} annotations | {float(r['class_annotation_coverage_pct']):.2f}%")
    benchmark=100*meta["selected_images"]/meta["full_images"]
    print(f"Image fraction: {benchmark:.4f}%")
    if args.dry_run:
        print("Dry run completed successfully! No charts created.")
        return
    out=args.report_dir/"charts"; out.mkdir(parents=True,exist_ok=True)
    chart_coverage(cov,out,benchmark)
    chart_counts(cov,out)
    chart_share(cov,out)
    chart_image_coverage(cov,out,benchmark)
    chart_geometry(geom,out,benchmark)
    chart_pooled(gr,out)
    chart_order(manifest,out,benchmark)
    print(f"Charts saved to: {out}")
    print("Day 23 training dataset visualization completed successfully!")


if __name__=="__main__":
    main()
