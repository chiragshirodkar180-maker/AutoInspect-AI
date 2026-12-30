"""Day 27: visualize training-only crack annotation audit and provisional review.

Reads the local Day 27 CSV/JSON outputs; no images, model, inference, training,
or original labels are changed. --dry-run performs validation without charts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/processed/evaluation/day27_crack_annotation_audit"
GROUPS = ("full_train", "day20", "day24")
STRATA = ("small_and_thin", "small_only", "thin_only", "neither")
STRATA_LABELS = ("Small and thin", "Small only", "Thin only", "Neither")
STRATA_COLORS = ("#e09a53", "#d7b27d", "#7192b3", "#159e98")
FLAGS = ("duplicate_box", "out_of_bounds", "near_image_edge", "same_class_iou50",
         "other_class_iou50", "same_class_containment80", "other_class_containment80",
         "nonstandard_orientation")
FLAG_LABELS = ("Exact duplicate box", "Out-of-bounds box", "Near image edge",
               "Same-class IoU ≥ 0.50", "Other-class IoU ≥ 0.50",
               "Same-class containment ≥ 0.80", "Other-class containment ≥ 0.80",
               "Nonstandard orientation")
CLASSES = ("dent", "scratch", "glass shatter", "lamp broken", "tire flat")
CLASS_IDS = (0, 1, 3, 4, 5)
STATUSES = ("correct", "ambiguous_class", "wrong_class", "loose_box",
            "incomplete_box", "unclear_damage", "other", "uncertain")
STATUS_LABELS = ("Visually acceptable", "Ambiguous class", "Wrong class", "Loose box",
                 "Incomplete box", "Unclear damage", "Other", "Uncertain")
EXPECTED_GEOMETRY = ((175, 84, 9, 383), (30, 14, 3, 62), (35, 17, 2, 76))
EXPECTED_IMAGES = (434, 75, 86)
EXPECTED_ANN = (651, 109, 130)
EXPECTED_FLAGS = (0, 0, 67, 0, 3, 22, 112, 0)
EXPECTED_COOCC = (250, 262, 11, 162, 16)
BASE_HASH = "0845a158acb7d68512aabacb2b51c4a6874ccfa8ae18a87ecd56342ef0b2a2db"
AWARE_HASH = "3966c5ec40d51d4111867e2a62b8056a89047462a15dad5f37249f500ae447f6"
LABEL_HASH = "70f645b3979ee6a6157bf9fca9c4def65b9f4893a36232a6cbfca7859d65dae8"
INK, GRAY, TEAL, ORANGE, BLUE = "#18324c", "#607387", "#159e98", "#d68a40", "#8fa5b9"
DARK = "#147b94"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames and len(reader.fieldnames)==len(set(reader.fieldnames)),
                f"Invalid CSV header: {path.name}")
        rows = list(reader)
    require(rows and all(None not in row and None not in row.values() for row in rows),
            f"Empty or malformed CSV: {path.name}")
    return rows


def index(rows, columns):
    result = {}
    for row in rows:
        key = tuple(row[c] for c in columns)
        require(key not in result, f"Duplicate record: {key}")
        result[key] = row
    return result


def percent(n, d):
    return 100*n/d if d else 0


def bit(row, field):
    v = int(row[field])
    require(v in (0,1), f"Non-binary {field}: {v}")
    return v


def compare_summary(rows, category, count, total, expected):
    keyed = index(rows, ("group", category))
    require(set(keyed)==set(expected), f"Unexpected {category} keys")
    for key, (n,d) in expected.items():
        row=keyed[key]
        require(int(row[count])==n and int(row[total])==d and
                math.isclose(float(row["share_pct"]),percent(n,d),abs_tol=.000051),
                f"Summary does not reconcile: {key}")


def load_reports(run):
    meta = json.loads((run/"experiment_settings.json").read_text(encoding="utf-8-sig"))
    expected_meta = dict(day=27,split="train",train_images=2816,train_annotations=6211,
                         crack_annotations=651,crack_images=434,day20_manifest_sha256=BASE_HASH,
                         day24_manifest_sha256=AWARE_HASH,training_label_digest_sha256=LABEL_HASH,
                         nominal_projection_px=480,small_area_lt_px2=1024,thin_side_lt_px=16,
                         edge_distance_le_px=2,overlap_iou_ge=.5,containment_ge=.8,
                         sample_seed=42,sample_size=48,
                         indicators_are_not_confirmed_annotation_errors=True)
    require(all(meta.get(k)==v for k,v in expected_meta.items()),
            "Day 27 settings differ from the completed audit.")
    require(set(meta["review_status_choices"])==set(STATUSES), "Review status schema differs.")
    details=read_csv(run/"crack_annotation_details.csv")
    images=read_csv(run/"crack_image_summary.csv")
    dindex=index(details,("image","annotation_index"))
    iindex=index(images,("image",))
    require(len(details)==651 and len(images)==434, "Unexpected original report row counts.")
    require({r["image"] for r in details}=={r["image"] for r in images},
            "Crack image and annotation reports disagree.")
    record_counts=Counter(r["image"] for r in details)
    for row in images:
        require(int(row["crack_count"])==record_counts[row["image"]]==int(row["class_2_count"]),
                "Per-image crack counts differ.")
        require(all(int(row[f"class_{c}_count"])>=0 for c in range(6)), "Negative class count.")
    for row in details:
        im=iindex[(row["image"],)]
        require(int(row["annotation_index"])>=1 and
                int(row["annotation_index"])<=sum(int(im[f"class_{c}_count"]) for c in range(6)),
                "Unexpected annotation index.")
        require(all(row[k]==im[k] for k in ("day20","day24","width","height","exif_orientation")),
                "Image and annotation metadata disagree.")
        w,h,a,short=(float(row[k]) for k in ("projected_width_px","projected_height_px",
                                           "projected_area_px2","projected_short_side_px"))
        require(all(math.isfinite(v) and v>0 for v in (w,h,a,short)) and
                math.isclose(w*h,a,rel_tol=2e-6,abs_tol=.001) and
                math.isclose(min(w,h),short,abs_tol=.000002),"Invalid projected geometry.")
        small,thin=bit(row,"small"),bit(row,"thin")
        # Rounding in exported geometry may be exactly at the threshold.
        require((abs(a-1024)<=.000001 or small==int(a<1024)) and
                (abs(short-16)<=.000001 or thin==int(short<16)), "Geometry flags disagree.")
        stratum=STRATA[0] if small and thin else STRATA[1] if small else STRATA[2] if thin else STRATA[3]
        require(row["geometry_stratum"]==stratum, "Inconsistent geometry stratum.")
        for flag in FLAGS:
            bit(row,flag)
        for flag,col,th in (("same_class_iou50","max_same_class_iou",.5),
                            ("other_class_iou50","max_other_class_iou",.5),
                            ("same_class_containment80","max_same_class_containment",.8),
                            ("other_class_containment80","max_other_class_containment",.8)):
            val=float(row[col])
            require(0<=val<=1 and (abs(val-th)<=.000001 or bit(row,flag)==int(val>=th)),
                    f"Overlap indicator mismatch: {flag}")
    geom,flags,coocc={}, {}, {}
    group_data={}
    for j,g in enumerate(GROUPS):
        ds=details if g=="full_train" else [r for r in details if bit(r,g)]
        ims=images if g=="full_train" else [r for r in images if bit(r,g)]
        require(len(ds)==EXPECTED_ANN[j] and len(ims)==EXPECTED_IMAGES[j],f"Unexpected subset count: {g}")
        group_data[g]=(ds,ims)
        for s in STRATA:
            geom[g,s]=(sum(r["geometry_stratum"]==s for r in ds),len(ds))
        require(tuple(geom[g,s][0] for s in STRATA)==EXPECTED_GEOMETRY[j],
                f"Unexpected geometry counts: {g}")
        for flag in FLAGS:
            flags[g,flag]=(sum(bit(r,flag) for r in ds),len(ds))
        for c,cls in zip(CLASS_IDS,CLASSES):
            coocc[g,cls]=(sum(int(r[f"class_{c}_count"])>0 for r in ims),len(ims))
    require(tuple(flags["full_train",f][0] for f in FLAGS)==EXPECTED_FLAGS, "Full indicator counts differ.")
    require(tuple(coocc["full_train",c][0] for c in CLASSES)==EXPECTED_COOCC, "Co-occurrence counts differ.")
    compare_summary(read_csv(run/"crack_geometry_summary.csv"),"geometry_stratum","crack_annotations",
                    "total_crack_annotations",geom)
    compare_summary(read_csv(run/"crack_quality_indicators.csv"),"indicator","flagged_annotations",
                    "total_crack_annotations",flags)
    compare_summary(read_csv(run/"crack_cooccurrence.csv"),"other_class","images_with_both",
                    "crack_images",coocc)

    # Independently reproduce the seeded review selection from the original detail order.
    rng=random.Random(42)
    sample=[]
    for s in STRATA:
        candidates=[r for r in details if r["geometry_stratum"]==s]
        rng.shuffle(candidates)
        sample.extend(candidates[:12])
    selected={(r["image"],r["annotation_index"]) for r in sample}
    remaining=[r for r in details if (r["image"],r["annotation_index"]) not in selected]
    rng.shuffle(remaining)
    sample.extend(remaining[:max(0,48-len(sample))])
    template=read_csv(run/"review_template.csv")
    review=read_csv(run/"review_completed.csv")
    tidx=index(template,("review_id",)); ridx=index(review,("review_id",))
    require(len(template)==len(review)==len(sample)==48 and
            set(tidx)==set(ridx)=={(f"R{i:03d}",) for i in range(1,49)},
            "Incomplete or unexpected review rows.")
    immutable=("review_id","panel","image","annotation_index","geometry_stratum","day20","day24","flags")
    for i,d in enumerate(sample,1):
        rid=f"R{i:03d}"
        t=tidx[(rid,)]; r=ridx[(rid,)]
        require(all(r[k]==t[k] for k in immutable),f"Review metadata changed: {rid}")
        require(t["panel"]==f"review_images/{rid}.jpg" and
                all(t[k]==d[k] for k in ("image","annotation_index","geometry_stratum","day20","day24"))
                and t["flags"]==";".join(f for f in FLAGS if bit(d,f)),
                f"Seeded sample/annotation identity mismatch: {rid}")
        require(r["review_status"] in STATUSES and r["notes"].strip(),
                f"Missing or unknown review status/notes: {rid}")
    require(len({r["image"] for r in review})==47 and
            tuple(sum(r["geometry_stratum"]==s for r in review) for s in STRATA)==(12,12,9,15),
            "Review sample geometry or unique image count differs.")
    return details, geom, flags, coocc, review


def setup():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
        "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
        "axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold",
        "figure.facecolor":"white","savefig.facecolor":"white"})


def header(title, subtitle, note, left=.10, bottom=.17, size=(12,6.6)):
    fig,ax=plt.subplots(figsize=size)
    fig.suptitle("AutoInspect AI - "+title,x=.07,y=.96,ha="left",weight="bold",fontsize=20)
    fig.text(.07,.889,subtitle,color=GRAY,fontsize=11)
    fig.text(.07,.045,note,color=GRAY,fontsize=9.5,wrap=True)
    fig.subplots_adjust(left=left,right=.96,top=.80,bottom=bottom)
    return fig,ax


def grid(ax, axis="y"):
    ax.grid(axis=axis,color="#dce5ed",linewidth=.8)
    ax.set_axisbelow(True)


def save(fig, target, name):
    fig.savefig(target/name,dpi=180,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)
    print(f"Saved: {name}")


def barh_labels(ax,bars,values,labels):
    for b,v,s in zip(bars,values,labels):
        ax.text(v+ax.get_xlim()[1]*.012,b.get_y()+b.get_height()/2,s,
                va="center",fontsize=10)


def plot_all(target, details, geom, flags, coocc, review):
    setup()
    sub="Day 27 | Original training split | 651 crack annotations in 434 images"
    rsub="Day 27 | AI-assisted provisional visual review | 48 annotations, 47 images"
    review_note="Stratified sample; descriptive judgments only, not dataset-wide error estimates."
    # 1. Exclusive full-training geometry composition.
    fig,ax=header("Crack geometry distribution",sub,
        "Nominal 480px projection. Small: box area < 1,024 px². Thin: shorter side < 16 px. Categories are exclusive.")
    counts=[geom["full_train",s][0] for s in STRATA]
    bars=ax.bar(np.arange(4),counts,color=STRATA_COLORS,width=.64)
    ax.bar_label(bars,labels=[f"{n} ({percent(n,651):.1f}%)" for n in counts],padding=5)
    ax.set_xticks(np.arange(4),STRATA_LABELS);ax.set_ylabel("Crack annotations");ax.set_ylim(0,max(counts)*1.20);grid(ax)
    save(fig,target,"crack_geometry_distribution.png")

    # 2. Overall coverage of the same-budget subsets.
    fig,ax=header("Same-budget crack coverage","Day 27 | 563 unique training images per subset | 19.99% image budget",
        "Coverage = selected crack-containing images / 434 or selected crack boxes / 651. Not model recall.")
    x=np.arange(2)
    for j,(label,col) in enumerate((("Day 20 sorted",BLUE),("Day 24 class-aware",TEAL))):
        v=[percent(EXPECTED_IMAGES[j+1],434),percent(EXPECTED_ANN[j+1],651)]
        b=ax.bar(x+(j-.5)*.30,v,.28,color=col,label=label)
        ax.bar_label(b,labels=[f"{n}/{d}\n({p:.2f}%)" for n,d,p in zip((EXPECTED_IMAGES[j+1],EXPECTED_ANN[j+1]),(434,651),v)],padding=4)
    ax.axhline(percent(563,2816),color=INK,ls="--",lw=1.4,label="19.99% image fraction")
    ax.set_xticks(x,["Images containing cracks","Crack annotations"]);ax.set_ylabel("Coverage of full training (%)")
    ax.set_ylim(0,27);ax.legend(loc="upper center",ncol=3,frameon=False);grid(ax)
    save(fig,target,"crack_subset_coverage.png")

    # 3. Geometry stratum-specific coverage with explicit denominators.
    fig,ax=header("Crack geometry coverage by subset","Day 27 | Same 563-image budget | Original training stratum denominators",
        "The thin-only stratum contains just 9 full-training annotations; small count differences change its percentage substantially.")
    x=np.arange(4)
    for j,(g,label,col) in enumerate((("day20","Day 20 sorted",BLUE),("day24","Day 24 class-aware",TEAL))):
        ns=[geom[g,s][0] for s in STRATA];ds=counts;v=[percent(n,d) for n,d in zip(ns,ds)]
        b=ax.bar(x+(j-.5)*.33,v,.31,color=col,label=label)
        ax.bar_label(b,labels=[f"{n}/{d}\n{p:.1f}%" for n,d,p in zip(ns,ds,v)],padding=4,fontsize=9)
    ax.axhline(percent(563,2816),color=INK,ls="--",lw=1.4,label="19.99% image fraction")
    ax.set_xticks(x,STRATA_LABELS);ax.set_ylabel("Coverage within each full-training stratum (%)")
    ax.set_ylim(0,50);ax.legend(loc="upper center",ncol=3,frameon=False);grid(ax)
    save(fig,target,"crack_geometry_subset_coverage.png")

    # 4. Continuous geometry: actual annotation-level projected measurements.
    fig,ax=header("Projected crack box geometry",sub,
        "One point per annotation (some points overlap). Thresholds reflect projected bounding boxes, not physical damage dimensions.")
    for s,l,col in zip(STRATA,STRATA_LABELS,STRATA_COLORS):
        ds=[r for r in details if r["geometry_stratum"]==s]
        ax.scatter([float(r["projected_area_px2"]) for r in ds],
                   [float(r["projected_short_side_px"]) for r in ds],s=18,alpha=.55,color=col,label=f"{l} ({len(ds)})",edgecolors="none")
    ax.axvline(1024,ls="--",color=INK,lw=1.2);ax.axhline(16,ls="--",color=INK,lw=1.2)
    ax.set_xscale("log");ax.set_yscale("log");ax.set_xlabel("Projected box area (px², log scale)")
    ax.set_ylabel("Projected shorter side (px, log scale)");ax.legend(frameon=False,ncol=2,loc="upper left");grid(ax,"both")
    save(fig,target,"crack_projected_geometry_scatter.png")

    # 5. Non-exclusive geometry/overlap indicators.
    fig,ax=header("Geometric and overlap indicators",sub,
        "Indicators can overlap. Containment = intersection / smaller box area. None of these flags proves a labeling error.",
        left=.31,size=(12,7))
    vs=[flags["full_train",f][0] for f in FLAGS]
    b=ax.barh(np.arange(len(FLAGS)),vs,color=[ORANGE if n else BLUE for n in vs])
    ax.set_yticks(np.arange(len(FLAGS)),FLAG_LABELS);ax.invert_yaxis()
    ax.set_xlabel("Flagged crack annotations (out of 651)");ax.set_xlim(0,max(vs)*1.30+1)
    barh_labels(ax,b,vs,[f"{n} ({percent(n,651):.1f}%)" for n in vs]);grid(ax,"x")
    save(fig,target,"crack_quality_indicators.png")

    # 6. Multi-label image co-occurrence.
    fig,ax=header("Other damage in crack-containing images",sub,
        "An image can contain several classes. Co-occurrence is not evidence of classification confusion.",left=.18)
    vs=[coocc["full_train",c][0] for c in CLASSES]
    b=ax.barh(np.arange(len(CLASSES)),vs,color=DARK)
    ax.set_yticks(np.arange(len(CLASSES)),[c.title() for c in CLASSES]);ax.invert_yaxis()
    ax.set_xlabel("Images containing both crack and the other class (out of 434)");ax.set_xlim(0,335)
    barh_labels(ax,b,vs,[f"{n} ({percent(n,434):.1f}%)" for n in vs]);grid(ax,"x")
    save(fig,target,"crack_class_cooccurrence.png")

    # 7. Provisional review category counts.
    fig,ax=header("Provisional visual review outcomes",rsub,review_note+
        " 'Visually acceptable' reflects the review rubric, not independently confirmed ground truth.",left=.22,size=(12,7))
    sc=Counter(r["review_status"] for r in review)
    vs=[sc[s] for s in STATUSES]
    b=ax.barh(np.arange(len(STATUSES)),vs,color=[TEAL]+[ORANGE]*(len(STATUSES)-1))
    ax.set_yticks(np.arange(len(STATUSES)),STATUS_LABELS);ax.invert_yaxis()
    ax.set_xlabel("Reviewed annotations");ax.set_xlim(0,max(vs)*1.30+1)
    barh_labels(ax,b,vs,[f"{n} ({percent(n,48):.1f}%)" for n in vs]);grid(ax,"x")
    save(fig,target,"crack_visual_review_status.png")

    # 8. Stratified sample outcomes by geometry.
    fig,ax=header("Visual review by geometry stratum",rsub,review_note+
        " Needs inspection includes every non-correct provisional status.")
    x=np.arange(4);accepted=[];pending=[]
    for s in STRATA:
        rs=[r for r in review if r["geometry_stratum"]==s]
        good=sum(r["review_status"]=="correct" for r in rs)
        accepted.append(good);pending.append(len(rs)-good)
    a=ax.bar(x,accepted,.60,color=TEAL,label="Visually acceptable")
    b=ax.bar(x,pending,.60,bottom=accepted,color=ORANGE,label="Needs further inspection")
    for bars,vals in ((a,accepted),(b,pending)):
        ax.bar_label(bars,labels=[str(n) if n else "" for n in vals],label_type="center",color="white",weight="bold")
    for i,(good,bad) in enumerate(zip(accepted,pending)):
        ax.text(i,good+bad+.25,f"n = {good+bad}",ha="center")
    ax.set_xticks(x,STRATA_LABELS);ax.set_ylabel("Reviewed annotations");ax.set_ylim(0,19);grid(ax)
    ax.legend(loc="upper center",ncol=2,frameon=False)
    save(fig,target,"crack_visual_review_by_geometry.png")

    # 9. Automated indicator presence vs provisional visual outcome.
    fig,ax=header("Automated indicators vs visual review",rsub,
        "A geometric indicator is neither proof of an error nor a guarantee that other boxes are correct. "+review_note)
    groups=[[r for r in review if not r["flags"]],[r for r in review if r["flags"]]]
    good=[sum(r["review_status"]=="correct" for r in rs) for rs in groups]
    bad=[len(rs)-n for rs,n in zip(groups,good)]
    x=np.arange(2)
    a=ax.bar(x,good,.50,color=TEAL,label="Visually acceptable")
    b=ax.bar(x,bad,.50,bottom=good,color=ORANGE,label="Needs further inspection")
    for bars,vals in ((a,good),(b,bad)):
        ax.bar_label(bars,labels=[str(n) if n else "" for n in vals],label_type="center",color="white",weight="bold")
    for i,rs in enumerate(groups):
        ax.text(i,len(rs)+.45,f"n = {len(rs)}",ha="center")
    ax.set_xticks(x,["No automated indicator","One or more indicators"])
    ax.set_ylabel("Reviewed annotations");ax.set_ylim(0,max(map(len,groups))*1.22+2)
    ax.legend(loc="upper center",ncol=2,frameon=False);grid(ax)
    save(fig,target,"crack_indicators_vs_visual_review.png")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    print("===== AUTOINSPECT AI - DAY 27 VISUALIZATION =====")
    data=load_reports(RUN)
    details,geom,flags,coocc,review=data
    print("Verified: 651 annotation, 434 image, 12 geometry, 24 indicator, 15 co-occurrence and 48 matched review rows.")
    print("Day 20 and Day 24 manifest metadata, label digest metadata and seeded review identities: match.")
    print("\n===== PROVISIONAL VISUAL REVIEW =====")
    sc=Counter(r["review_status"] for r in review)
    for s in STATUSES:
        print(f"{s:20s} {sc[s]:2d}/48 ({percent(sc[s],48):.2f}%)")
    print("\n===== PROVISIONAL REVIEW BY GEOMETRY =====")
    for s in STRATA:
        rs=[r for r in review if r["geometry_stratum"]==s]
        n=sum(r["review_status"]=="correct" for r in rs)
        print(f"{s:16s} | {len(rs):2d} reviewed | {n:2d} acceptable | {len(rs)-n:2d} needs inspection")
    print("Review is AI-assisted, provisional and stratified; no full-dataset error-rate estimate.")
    if args.dry_run:
        print("Dry run completed successfully! No charts created.")
        return
    output=RUN/"charts"
    require(not output.exists(),f"Charts already exist: {output}. Rename or preserve them before rerunning.")
    stage=Path(tempfile.mkdtemp(prefix=".day27_charts_",dir=RUN))
    try:
        plot_all(stage,*data)
        require(len(list(stage.glob("*.png")))==9,"Expected nine visualizations.")
        require(not output.exists(),"Charts directory appeared during rendering.")
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    print(f"Charts saved to: {output}")
    print("Day 27 crack annotation audit visualization completed successfully!")


if __name__=="__main__":
    main()
