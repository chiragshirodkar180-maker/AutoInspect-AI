"""Day 27 - training-only crack annotation audit (read-only dataset).
Requires the Day 23 audit script, Pillow, PyYAML and Ultralytics.
Dry run checks all label rows and image headers without writing anything.
Real run creates separate audit reports and visual review panels, not labels.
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

from PIL import Image, ImageDraw, ImageFont, ImageOps
import audit_training_dataset as day23

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/processed/evaluation/day27_crack_annotation_audit"
DAY24 = ROOT / "data/processed/evaluation/day24_class_aware_subset"
BASE_HASH = "0845a158acb7d68512aabacb2b51c4a6874ccfa8ae18a87ecd56342ef0b2a2db"
AWARE_HASH = "3966c5ec40d51d4111867e2a62b8056a89047462a15dad5f37249f500ae447f6"
COUNTS = (1806, 2560, 651, 475, 494, 225)
NAMES = day23.NAMES
SEED = 42
STRATA = ("small_and_thin", "small_only", "thin_only", "neither")
FLAGS = ("duplicate_box", "out_of_bounds", "near_image_edge", "same_class_iou50",
         "other_class_iou50", "same_class_containment80", "other_class_containment80",
         "nonstandard_orientation")
require = day23.require


def digest(names):
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def corners(record):
    _, x, y, w, h, _ = record
    return x-w/2, y-h/2, x+w/2, y+h/2


def overlap(a, b):
    l, t, r, bot = corners(a)
    L, T, R, B = corners(b)
    inter = max(0, min(r, R)-max(l, L))*max(0, min(bot, B)-max(t, T))
    area_a, area_b = a[3]*a[4], b[3]*b[4]
    return inter/(area_a+area_b-inter), inter/min(area_a, area_b)


def load_dataset():
    images, labels = day23.verify_config()
    paths, budget, version = day23.select_images(images)
    images, labels = images.resolve(), labels.resolve()
    names = [p.relative_to(images).as_posix() for p in paths]
    baseline = set(names[:budget])
    require(budget == 563 and digest(names[:budget]) == BASE_HASH, "Day 20 manifest differs")
    selected = (DAY24 / "selected_images_relative.txt").read_text(encoding="utf-8-sig").splitlines()
    require(len(selected) == len(set(selected)) == budget and digest(selected) == AWARE_HASH,
            "Day 24 manifest identity differs")
    aware = set(selected)
    require(aware <= set(names), "Day 24 manifest contains non-training images")
    details, image_rows, records_by_image = [], [], {}
    totals, base_counts, aware_counts = Counter(), Counter(), Counter()
    used_labels = set()
    label_hash = hashlib.sha256()
    for n, (name, path) in enumerate(zip(names, paths), 1):
        label = (labels / Path(name).with_suffix(".txt")).resolve()
        require(label.is_relative_to(labels) and label not in used_labels,
                f"Unexpected label path: {label}")
        used_labels.add(label)
        rows = day23.read_labels(label)
        label_hash.update(name.encode("utf-8")+b"\0"+hashlib.sha256(label.read_bytes()).digest())
        classes = Counter(r[0] for r in rows)
        totals.update(classes)
        if name in baseline:
            base_counts.update(classes)
        if name in aware:
            aware_counts.update(classes)
        width, height, orientation = day23.image_geometry(path)
        gain = min(480/width, 480/height)
        if classes[2]:
            records_by_image[name] = rows
            image_rows.append(dict(image=name, width=width, height=height,
                                   exif_orientation=orientation, day20=int(name in baseline),
                                   day24=int(name in aware), crack_count=classes[2],
                                   **{f"class_{c}_count": classes[c] for c in range(6)}))
            repeats = Counter(r[:5] for r in rows)
            for i, a in enumerate(rows, 1):
                if a[0] != 2:
                    continue
                _, x, y, w, h, outside = a
                bw, bh = w*width*gain, h*height*gain
                small, thin = bw*bh < 1024, min(bw, bh) < 16
                stratum = ("small_and_thin" if small and thin else "small_only" if small
                           else "thin_only" if thin else "neither")
                same_iou = other_iou = same_cont = other_cont = 0.0
                other_class, other_index, other_best = "", "", -1.0
                for j, b in enumerate(rows, 1):
                    if i == j:
                        continue
                    iou, cont = overlap(a, b)
                    if b[0] == 2:
                        same_iou, same_cont = max(same_iou, iou), max(same_cont, cont)
                    else:
                        other_iou, other_cont = max(other_iou, iou), max(other_cont, cont)
                        if iou > 0 and iou > other_best:
                            other_best, other_class, other_index = iou, NAMES[b[0]], j
                l, t, r, b = corners(a)
                edge = min(l*width*gain, t*height*gain,
                           (1-r)*width*gain, (1-b)*height*gain) <= 2
                details.append(dict(image=name, annotation_index=i,
                    day20=int(name in baseline), day24=int(name in aware),
                    width=width, height=height, exif_orientation=orientation,
                    x_center=x, y_center=y, box_width=w, box_height=h,
                    projected_width_px=round(bw, 6), projected_height_px=round(bh, 6),
                    projected_area_px2=round(bw*bh, 6),
                    projected_short_side_px=round(min(bw, bh), 6),
                    aspect_ratio=round(max(bw,bh)/min(bw,bh), 6),
                    small=int(small), thin=int(thin), geometry_stratum=stratum,
                    max_same_class_iou=round(same_iou,6), max_other_class_iou=round(other_iou,6),
                    max_same_class_containment=round(same_cont,6),
                    max_other_class_containment=round(other_cont,6),
                    best_iou_other_class=other_class, best_iou_other_annotation=other_index,
                    duplicate_box=int(repeats[a[:5]]>1), out_of_bounds=outside,
                    near_image_edge=int(edge), same_class_iou50=int(same_iou>=.5),
                    other_class_iou50=int(other_iou>=.5),
                    same_class_containment80=int(same_cont>=.8),
                    other_class_containment80=int(other_cont>=.8),
                    nonstandard_orientation=int(orientation != 1)))
        if n % 500 == 0:
            print(f"Audited {n}/{len(paths)} training images")
    require(tuple(totals[c] for c in range(6)) == COUNTS, "Full training class counts changed")
    require(tuple(base_counts[c] for c in range(6)) == (336,383,109,143,120,100),
            "Day 20 subset counts changed")
    require(tuple(aware_counts[c] for c in range(6)) == (361,512,130,95,99,45),
            "Day 24 subset counts changed")
    require(not any(p.resolve() not in used_labels for p in labels.rglob("*.txt")),
            "Unexpected orphan training labels")
    require(len(details)==651 and len(image_rows)==434, "Crack counts differ from Day 23")
    require(sum(d["small"] for d in details)==259 and sum(d["thin"] for d in details)==184,
            "Crack nominal geometry differs from Day 23")
    return images, details, image_rows, records_by_image, label_hash.hexdigest(), version


def pick_sample(details):
    rng = random.Random(SEED)
    selected = []
    for stratum in STRATA:
        candidates = [d for d in details if d["geometry_stratum"] == stratum]
        rng.shuffle(candidates)
        selected.extend(candidates[:12])
    ids = {(d["image"], d["annotation_index"]) for d in selected}
    remaining = [d for d in details if (d["image"], d["annotation_index"]) not in ids]
    rng.shuffle(remaining)
    selected.extend(remaining[:max(0,48-len(selected))])
    return selected


def summaries(details, images):
    geometry, indicators, cooccurrence = [], [], []
    for group in ("full_train", "day20", "day24"):
        ds = details if group=="full_train" else [d for d in details if d[group]]
        ims = images if group=="full_train" else [d for d in images if d[group]]
        for stratum in STRATA:
            count = sum(d["geometry_stratum"]==stratum for d in ds)
            geometry.append(dict(group=group, geometry_stratum=stratum, crack_annotations=count,
                                 total_crack_annotations=len(ds), share_pct=round(100*count/len(ds),4)))
        for flag in FLAGS:
            count = sum(d[flag] for d in ds)
            indicators.append(dict(group=group, indicator=flag, flagged_annotations=count,
                                   total_crack_annotations=len(ds), share_pct=round(100*count/len(ds),4)))
        for c in (0,1,3,4,5):
            count = sum(d[f"class_{c}_count"]>0 for d in ims)
            cooccurrence.append(dict(group=group, other_class=NAMES[c], images_with_both=count,
                                    crack_images=len(ims), share_pct=round(100*count/len(ims),4)))
    return geometry, indicators, cooccurrence


def csv_write(path, rows):
    require(bool(rows), f"No rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def panel(path, rows, detail, destination, review_id):
    with Image.open(path) as original:
        im = ImageOps.exif_transpose(original).convert("RGB")
    W,H = im.size
    canvas = Image.new("RGB",(1200,720),"#f4f7fa")
    draw = ImageDraw.Draw(canvas)
    draw.text((22,15),f"{review_id} | Crack label #{detail['annotation_index']} | {detail['geometry_stratum']}",
              font=font(23),fill="#163246")
    draw.text((22,48),detail["image"],font=font(15),fill="#45627a")
    draw.text((22,82),"Full image: teal = target; orange = other annotation",font=font(18),fill="#163246")
    draw.text((620,82),"Target region: unmarked context crop",font=font(18),fill="#163246")
    # Maintain image aspect ratio and show the original boxes on the overview.
    overview = ImageOps.contain(im,(570,535))
    ox,oy=22+(570-overview.width)//2,112+(535-overview.height)//2
    canvas.paste(overview,(ox,oy))
    draw = ImageDraw.Draw(canvas)
    def box_coords(row):
        l,t,r,b=corners(row)
        return (ox+max(0,min(1,l))*overview.width,oy+max(0,min(1,t))*overview.height,
                ox+max(0,min(1,r))*overview.width,oy+max(0,min(1,b))*overview.height)
    idx=detail["annotation_index"]-1
    for j,row in enumerate(rows):
        if j!=idx:
            draw.rectangle(box_coords(row),outline="#ffad47",width=2)
    draw.rectangle(box_coords(rows[idx]),outline="#00e2d4",width=4)
    l,t,r,b=corners(rows[idx])
    px=max((r-l)*W*.50, W*.025)
    py=max((b-t)*H*.50, H*.025)
    region=(max(0,math.floor(l*W-px)),max(0,math.floor(t*H-py)),
            min(W,math.ceil(r*W+px)),min(H,math.ceil(b*H+py)))
    require(region[2]>region[0] and region[3]>region[1],f"Cannot render crop: {path}")
    crop=ImageOps.contain(im.crop(region),(558,535))
    canvas.paste(crop,(620+(558-crop.width)//2,112+(535-crop.height)//2))
    draw = ImageDraw.Draw(canvas)
    draw.text((22,656),f"Nominal 480px box: {detail['projected_width_px']:.1f} x {detail['projected_height_px']:.1f} px | Day 24 subset: {bool(detail['day24'])}",
              font=font(17),fill="#163246")
    # Keep flag list in CSV; use compact display to avoid clipping on panels.
    draw.text((22,683),f"{sum(detail[k] for k in FLAGS)} geometric/overlap indicators | Visual judgment required (see review_template.csv)",
              font=font(16),fill="#45627a")
    canvas.save(destination,quality=92)


def save_report(images, details, image_rows, records, selected, geometry, indicators,
                cooccurrence, label_hash, version):
    require(not OUTPUT.exists(), f"Output already exists: {OUTPUT}. Preserve or rename it before rerunning.")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".day27_",dir=OUTPUT.parent))
    try:
        csv_write(stage/"crack_annotation_details.csv",details)
        csv_write(stage/"crack_image_summary.csv",image_rows)
        csv_write(stage/"crack_geometry_summary.csv",geometry)
        csv_write(stage/"crack_quality_indicators.csv",indicators)
        csv_write(stage/"crack_cooccurrence.csv",cooccurrence)
        panels=stage/"review_images"
        panels.mkdir()
        review=[]
        for i,d in enumerate(selected,1):
            rid=f"R{i:03d}"
            panel(images/d["image"],records[d["image"]],d,panels/f"{rid}.jpg",rid)
            review.append(dict(review_id=rid,panel=f"review_images/{rid}.jpg",
                               image=d["image"],annotation_index=d["annotation_index"],
                               geometry_stratum=d["geometry_stratum"],day20=d["day20"],day24=d["day24"],
                               flags=";".join(k for k in FLAGS if d[k]),
                               review_status="",notes=""))
            if i%12==0:
                print(f"Rendered {i}/{len(selected)} review panels")
        csv_write(stage/"review_template.csv",review)
        (stage/"experiment_settings.json").write_text(json.dumps(dict(
            day=27,split="train",ultralytics_version=version,train_images=2816,
            train_annotations=6211,crack_annotations=len(details),crack_images=len(image_rows),
            day20_manifest_sha256=BASE_HASH,day24_manifest_sha256=AWARE_HASH,
            training_label_digest_sha256=label_hash,nominal_projection_px=480,
            small_area_lt_px2=1024,thin_side_lt_px=16,edge_distance_le_px=2,
            overlap_iou_ge=.5,containment_ge=.8,sample_seed=SEED,sample_size=len(review),
            sample_method="12 random annotations per exclusive geometry stratum; fill shortfall from remaining rows",
            review_status_choices=["correct","ambiguous_class","wrong_class","loose_box",
                                   "incomplete_box","unclear_damage","other","uncertain"],
            indicators_are_not_confirmed_annotation_errors=True,
            manual_review_pending=True),indent=2),encoding="utf-8")
        require(not OUTPUT.exists(),"Output appeared during audit")
        stage.rename(OUTPUT)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 27 CRACK ANNOTATION AUDIT =====")
    if not args.dry_run:
        require(not OUTPUT.exists(),f"Output already exists: {OUTPUT}")
    images,details,image_rows,records,label_hash,version=load_dataset()
    geometry,indicators,cooccurrence=summaries(details,image_rows)
    selected=pick_sample(details)
    print(f"Ultralytics: {version} | Training only | Day 20 and Day 24 manifest hashes: match")
    print(f"Verified: 2816 images, 6211 annotations | {len(image_rows)} crack images, {len(details)} crack annotations")
    print("\n===== CRACK GEOMETRY AND SUBSET COVERAGE =====")
    for group in ("full_train","day20","day24"):
        ds=details if group=="full_train" else [d for d in details if d[group]]
        ims=image_rows if group=="full_train" else [d for d in image_rows if d[group]]
        print(f"{group:12s} | {len(ims)} crack images | {len(ds)} cracks | "
              f"small {sum(d['small'] for d in ds)} | thin {sum(d['thin'] for d in ds)}")
        print("  "+ " | ".join(f"{s}: {sum(d['geometry_stratum']==s for d in ds)}" for s in STRATA))
    print("\n===== GEOMETRIC / OVERLAP INDICATORS (NOT CONFIRMED ERRORS) =====")
    for row in indicators:
        if row["group"]=="full_train":
            print(f"{row['indicator']:30s} {row['flagged_annotations']:3d}/{row['total_crack_annotations']}")
    print("\n===== CLASS CO-OCCURRENCE IN CRACK IMAGES =====")
    for row in cooccurrence:
        if row["group"]=="full_train":
            print(f"{row['other_class']:15s} {row['images_with_both']}/{row['crack_images']}")
    print(f"Review sample: {len(selected)} annotations, {len(set(d['image'] for d in selected))} unique images, seed {SEED}")
    for s in STRATA:
        print(f"  {s}: {sum(d['geometry_stratum']==s for d in selected)}")
    print(f"Training label SHA256: {label_hash}")
    if args.dry_run:
        print("Dry run completed successfully! No files created, no training or inference.")
        return
    save_report(images,details,image_rows,records,selected,geometry,indicators,cooccurrence,label_hash,version)
    print(f"Reports and review panels saved to: {OUTPUT}")
    print("Day 27 crack annotation audit completed successfully! Manual visual review pending.")


if __name__=="__main__":
    main()
