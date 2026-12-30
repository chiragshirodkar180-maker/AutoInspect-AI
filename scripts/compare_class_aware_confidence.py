"""AutoInspect AI - Day 26: controlled fixed-confidence diagnostics.

Compare Day 20 and Day 25 at 320/480px, keeping Day 21's matcher and
post-NMS threshold filtering. Verify checkpoint and validation identities
against Day 25 and historical counts against Day 21. No training or test
evaluation. All reports are written to a new run directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from analyze_detection_errors import (
    ROOT, IMAGES, LABELS, NAMES, IMAGE_EXTENSIONS, ERROR_TYPES,
    read_ground_truth, read_predictions, match_events, save_example,
)
from evaluate_confidence_thresholds import new_counts, summarize
from compare_detection_diagnostics import record_events, rank
from compare_class_aware_training import (
    val_paths_and_hashes, digest, require, class_names,
)

EVAL = ROOT / "data/processed/evaluation"
TRAIN = ROOT / "data/processed/training"
DAY21 = EVAL / "day21_confidence_optimization"
DAY25 = EVAL / "day25_class_aware_training"
OUTPUT = EVAL / "day26_class_aware_confidence"
CHECKPOINTS = {
    "Day 20": TRAIN / "cpu_pilot_480_20pct_6epochs_scale01/weights/best.pt",
    "Day 25": TRAIN / "cpu_pilot_480_20pct_6epochs_scale01_class_aware/weights/best.pt",
}
RESOLUTIONS = (320, 480)
THRESHOLDS = (.01, .05, .10, .15, .20, .25, .35, .50, .65, .75, .85, .90)
DETAIL_THRESHOLDS = (.01, .05, .10, .20, .25)
FIXED = .25
MATCH_IOU, LOWER_IOU, NMS_IOU, MAX_DET = .50, .10, .70, 300
COUNTS = (501, 728, 177, 135, 141, 62)
COUNT_KEYS = ("ground_truth", "predictions", "true_positives", "false_positives", "false_negatives")
METRICS = ("precision_percent", "recall_percent", "f1_percent", "weak_class_recall_percent")
GT_EVENTS = ("true_positive", "classification_error", "localization_error",
             "classification_and_localization_error", "missed_ground_truth")
WEAK = (0, 1, 2)
GROUPS = [(name, (i,)) for i, name in enumerate(NAMES)] + [
    ("weak classes", WEAK), ("all classes", tuple(range(6)))]

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def write_csv(path, rows, fields=None):
    require(bool(rows) or fields is not None, f"No rows for {path.name}")
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def case_key(row):
    return (row["model"], int(row["evaluation_resolution"]), float(row["threshold"]))

def old_counts(row):
    r = {k: int(row[k]) for k in COUNT_KEYS}
    require(min(r.values()) >= 0 and r["ground_truth"] == r["true_positives"] + r["false_negatives"]
            and r["predictions"] == r["true_positives"] + r["false_positives"],
            "Historical counts do not reconcile")
    return r

def load_baseline(folder):
    meta = read_json(folder / "experiment_settings.json")
    expected = dict(dataset_split="validation", smoke_test=False,
                    inference_confidence=.01, match_iou=MATCH_IOU, lower_iou=LOWER_IOU,
                    nms_iou=NMS_IOU, max_det=MAX_DET, device="cpu",
                    fixed_comparison_threshold=FIXED)
    require(all(meta.get(k) == v for k,v in expected.items())
            and tuple(meta["thresholds"]) == THRESHOLDS, "Day 21 diagnostic settings differ")
    cases = [r for r in meta["cases"] if r["model"] == "Day 20"]
    require(len(cases) == 2 and {int(r["evaluation_resolution"]) for r in cases} == set(RESOLUTIONS),
            "Day 21 must contain two Day 20 cases")
    for r in cases:
        require(r["images_analyzed"] == 810 and r["ground_truth_annotations"] == 1744
                and str(r["checkpoint"]).replace("\\", "/") == CHECKPOINTS["Day 20"].relative_to(ROOT).as_posix(),
                "Day 21 Day 20 case identity differs")
    overall, classes = {}, {}
    for row in read_csv(folder / "checkpoint_threshold_comparison.csv"):
        if row["model"] != "Day 20":
            continue
        _, size, t = case_key(row)
        require((size,t) not in overall, "Duplicate historical overall row")
        overall[size,t] = old_counts(row)
    for row in read_csv(folder / "per_class_threshold_comparison.csv"):
        if row["model"] != "Day 20":
            continue
        _, size, t = case_key(row)
        c = int(row["class_id"])
        require(0 <= c < 6 and row["class"] == NAMES[c] and (size,t,c) not in classes,
                "Duplicate or invalid historical class row")
        v = old_counts(row)
        require(v["ground_truth"] == COUNTS[c], "Historical class count differs")
        classes[size,t,c] = v
    require(set(overall) == {(s,t) for s in RESOLUTIONS for t in THRESHOLDS}
            and set(classes) == {(s,t,c) for s in RESOLUTIONS for t in THRESHOLDS for c in range(6)},
            "Expected 24 Day 20 overall and 144 class baseline rows")
    for (s,t), r in overall.items():
        require(all(r[k] == sum(classes[s,t,c][k] for c in range(6)) for k in COUNT_KEYS),
                "Historical class totals differ")
    return meta, overall, classes

def verify_inputs(args):
    import torch
    import ultralytics
    meta = read_json(args.day25_dir / "experiment_settings.json")
    expected = {"day": 25, "split": "val", "validation_images": 810, "annotations": 1744,
                "class_counts": dict(zip(NAMES, COUNTS)), "historical_baseline_match": True}
    require(all(meta.get(k) == v for k,v in expected.items()), "Day 25 comparison metadata differs")
    require(tuple(meta["evaluation_resolutions"]) == RESOLUTIONS, "Day 25 evaluation sizes differ")
    require(meta["ultralytics_version"] == ultralytics.__version__ == "8.4.251"
            and str(meta["pytorch_version"]) == str(torch.__version__) == "2.16.0+cpu",
            "Software differs from Day 25")
    hashes = {}
    for name, path in CHECKPOINTS.items():
        record = meta["checkpoints"][name]
        require(path.is_file() and record["path"] == path.relative_to(ROOT).as_posix(),
                f"Missing checkpoint or path mismatch: {path}")
        hashes[name] = digest(path)
        require(hashes[name] == record["sha256"], f"{name} checkpoint SHA256 mismatch")
    paths, path_hash, label_hash = val_paths_and_hashes()
    require(path_hash == meta["validation_manifest_sha256"] and label_hash == meta["validation_label_sha256"],
            "Validation manifest or label hash differs from Day 25")
    # Use exactly Day 21's flat sorted validation image set and filename order.
    files = sorted(p for p in IMAGES.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    require(len(files) == 810 and len({p.stem for p in files}) == 810
            and {p.resolve() for p in files} == set(paths), "Validation image set differs from Day 21 layout")
    # Also validate clipped geometry using the original Day 14 reader.
    counts = Counter(g.class_id for p in files for g in read_ground_truth(LABELS / (p.stem+".txt"), 1, 1))
    require(tuple(counts[i] for i in range(6)) == COUNTS, "Day 14 ground truth count mismatch")
    if args.limit is not None:
        require(0 < args.limit < len(files), "--limit must be between 1 and 809")
    baseline_meta, overall, classes = load_baseline(args.day21_dir)
    require(baseline_meta.get("ultralytics_version") == ultralytics.__version__,
            "Day 21 Ultralytics version differs")
    return files if args.limit is None else files[:args.limit], hashes, path_hash, label_hash, overall, classes

def geometry(g, width, height):
    # Consistent 480px nominal projection for BOTH model resolutions,
    # so paired size groups contain the same ground truth annotations.
    x1,y1,x2,y2 = g.xyxy
    scale = min(480 / width, 480 / height)
    w,h = (x2-x1)*scale, (y2-y1)*scale
    return dict(projected_area=w*h, projected_short_side=min(w,h),
                small=int(w*h < 1024), thin=int(min(w,h) < 16))

def evaluate_case(name, size, files, out, YOLO, cv2):
    model = YOLO(str(CHECKPOINTS[name]))
    require(class_names(model.names) == NAMES, "Unexpected checkpoint class mapping")
    case = dict(model=name, evaluation_resolution=size)
    counts = {t: new_counts() for t in THRESHOLDS}
    hist = {t: Counter() for t in THRESHOLDS}
    details, sampled = [], Counter()
    total_gt, capped = 0,0
    examples = out / "crack_examples" / f"{name.lower().replace(' ','_')}_{size}"
    examples.mkdir(parents=True)
    start = time.perf_counter()
    print(f"\nEvaluating {name} / {size}px: {len(files)} images...")
    for i,p in enumerate(files,1):
        # Match the Day 21 single-image prediction settings exactly.
        result = model.predict(source=str(p), imgsz=size, conf=.01, iou=NMS_IOU,
                               max_det=MAX_DET, device="cpu", verbose=False, save=False)[0]
        height,width = result.orig_shape
        gt = read_ground_truth(LABELS / (p.stem+".txt"), width, height)
        preds = read_predictions(result)
        total_gt += len(gt)
        capped += int(len(preds) >= MAX_DET)
        geoms = [geometry(g,width,height) for g in gt]
        for t in THRESHOLDS:
            retained = preds if t == THRESHOLDS[0] else [pred for pred in preds if pred.confidence > t]
            events = match_events(gt,retained,MATCH_IOU,LOWER_IOU)
            record_events(counts[t],hist[t],gt,retained,events)
            if t not in DETAIL_THRESHOLDS:
                continue
            seen = set()
            for e in events:
                idx = e.gt_index
                if idx is None:
                    continue
                require(idx not in seen and e.error_type in GT_EVENTS, "Invalid GT event")
                seen.add(idx)
                g = gt[idx]
                pred = retained[e.pred_index] if e.pred_index is not None else None
                example = ""
                if g.class_id == 2 and t == FIXED and sampled[e.error_type] < 3:
                    sampled[e.error_type] += 1
                    path = examples / f"{e.error_type}_{sampled[e.error_type]:02d}.jpg"
                    save_example(cv2,result,e,gt,retained,path,p.name)
                    require(path.is_file(), "Crack example was not written")
                    example = path.relative_to(out).as_posix()
                details.append({**case, "threshold":t,"image":p.name,"gt_index":idx,
                                "class_id":g.class_id,"class":NAMES[g.class_id],
                                "image_width":width,"image_height":height,
                                **geoms[idx],"event":e.error_type,
                                "paired_prediction_class":NAMES[pred.class_id] if pred else "",
                                "paired_prediction_confidence":pred.confidence if pred else "",
                                "event_iou_or_overlap":e.iou if e.iou is not None else "",
                                "example_image":example})
            require(len(seen) == len(gt), "Incomplete GT event assignment")
        if i == 1 or i % 50 == 0 or i == len(files):
            print(f"Processed {i}/{len(files)}")
    overall, classes, errors = [],[],[]
    for t in THRESHOLDS:
        a,b = summarize(counts[t],t)
        h = hist[t]
        pair = sum(h[k] for k in ERROR_TYPES[:3])
        require(a["ground_truth"] == total_gt and a["true_positives"] == h["true_positive"]
                and a["false_positives"] == pair + h["extra_overlapping_prediction"] + h["unmatched_prediction"]
                and a["false_negatives"] == pair + h["missed_ground_truth"], "Event totals disagree")
        overall.append({**case,**a})
        classes.extend({**case,**r} for r in b)
        errors.extend({**case,"threshold":t,"error_type":kind,"count":h[kind]}
                      for kind in ("true_positive",*ERROR_TYPES))
        if t in DETAIL_THRESHOLDS:
            sub = [r for r in details if r["threshold"] == t]
            for c in range(6):
                group = [r for r in sub if r["class_id"] == c]
                require(len(group) == b[c]["ground_truth"]
                        and sum(r["event"] == "true_positive" for r in group) == b[c]["true_positives"],
                        "Detailed class counts disagree")
    best = max(overall,key=rank)
    print(f"Best tested pooled F1: {best['f1_percent']:.2f}% at {best['threshold']:.2f}")
    if capped:
        print(f"WARNING: {capped} images reached max_det at the minimum threshold.")
    return overall, classes, errors, details, {**case,"checkpoint":CHECKPOINTS[name].relative_to(ROOT).as_posix(),
                "images_analyzed":len(files),"ground_truth_annotations":total_gt,
                "images_reaching_max_det":capped,"elapsed_seconds":round(time.perf_counter()-start,2)}

def size_summary(details):
    rows=[]
    for name in CHECKPOINTS:
        for size in RESOLUTIONS:
            for t in DETAIL_THRESHOLDS:
                subset=[r for r in details if case_key(r)==(name,size,t)]
                for label,ids in GROUPS:
                    group=[r for r in subset if r["class_id"] in ids]
                    for strat,bucket,filtered in [
                        ("overall","all",group),
                        ("small","area >= 1024",[r for r in group if not r["small"]]),
                        ("small","area < 1024",[r for r in group if r["small"]]),
                        ("thin","short side >= 16",[r for r in group if not r["thin"]]),
                        ("thin","short side < 16",[r for r in group if r["thin"]])]:
                        h=Counter(r["event"] for r in filtered)
                        n,tp=len(filtered),h["true_positive"]
                        rows.append(dict(model=name,evaluation_resolution=size,threshold=t,class_group=label,
                                         stratification=strat,bucket=bucket,ground_truth=n,true_positives=tp,
                                         false_negatives=n-tp,recall_percent=round(100*tp/n,4) if n else "",
                                         **{k:h[k] for k in GT_EVENTS[1:]}))
    return rows

def paired_transitions(details):
    index={}
    for r in details:
        if r["class_id"] not in WEAK:
            continue
        key=(r["model"],r["evaluation_resolution"],r["threshold"],r["image"],r["gt_index"])
        require(key not in index,"Duplicate weak-class detail row")
        index[key]=r
    old={k[1:] for k in index if k[0]=="Day 20"}
    new={k[1:] for k in index if k[0]=="Day 25"}
    require(old == new,"Weak-class GT identities differ")
    counts=Counter()
    crack=[]
    for size,t,image,idx in sorted(old):
        a,b=index["Day 20",size,t,image,idx],index["Day 25",size,t,image,idx]
        require(all(a[k]==b[k] for k in ("class_id","image_width","image_height","projected_area","projected_short_side","small","thin")),
                "Paired GT geometry or class differs")
        x,y=a["event"]=="true_positive",b["event"]=="true_positive"
        state="both_matched" if x and y else "day20_only" if x else "day25_only" if y else "neither_matched"
        for group in (a["class"],"weak classes"):
            counts[size,t,group,state]+=1
        if a["class_id"]==2:
            crack.append(dict(evaluation_resolution=size,threshold=t,image=image,gt_index=idx,
                              projected_area=a["projected_area"],projected_short_side=a["projected_short_side"],
                              small=a["small"],thin=a["thin"],day20_event=a["event"],day25_event=b["event"],
                              transition=state,day20_example=a["example_image"],day25_example=b["example_image"]))
    summary=[]
    for size in RESOLUTIONS:
        for t in DETAIL_THRESHOLDS:
            for group in ("dent","scratch","crack","weak classes"):
                c={state:counts[size,t,group,state] for state in ("both_matched","day20_only","day25_only","neither_matched")}
                n=sum(c.values())
                summary.append(dict(evaluation_resolution=size,threshold=t,class_group=group,ground_truth=n,**c,
                                    day20_true_positives=c["both_matched"]+c["day20_only"],
                                    day25_true_positives=c["both_matched"]+c["day25_only"],
                                    net_tp_change=c["day25_only"]-c["day20_only"]))
    return summary,crack

def baseline_rows(overall, classes, old_overall, old_classes):
    rows=[]
    for group,current,previous in (("overall",overall,old_overall),("class",classes,old_classes)):
        for r in current:
            if r["model"]!="Day 20":
                continue
            key=(r["evaluation_resolution"],r["threshold"])
            if group=="class":
                key+=(r["class_id"],)
            for metric in COUNT_KEYS:
                a,b=previous[key][metric],r[metric]
                rows.append(dict(evaluation_resolution=key[0],threshold=key[1],group=group,
                                 class_id=key[2] if group=="class" else "",metric=metric,
                                 day21_count=a,day26_count=b,difference=b-a,match=int(a==b)))
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--limit",type=int,help="Smoke test first N sorted images (not a full evaluation)")
    parser.add_argument("--day21-dir",type=Path,default=DAY21)
    parser.add_argument("--day25-dir",type=Path,default=DAY25)
    args=parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 26 CONFIDENCE COMPARISON =====")
    files,hashes,path_hash,label_hash,old_overall,old_classes=verify_inputs(args)
    print("Day 25 checkpoint SHA256 and validation path/label identity: match")
    print("Day 21 historical settings and 24 overall / 144 class baseline rows: verified")
    print("Original validation: 810 images, 1744 annotations, 177 cracks")
    print(f"Images per case: {len(files)} | Models: Day 20 / Day 25 | Resolutions: {RESOLUTIONS}")
    print(f"Thresholds: {THRESHOLDS} | Match IoU {MATCH_IOU:.2f} | NMS IoU {NMS_IOU:.2f}")
    print(f"Detailed GT and paired weak-class analysis: {DETAIL_THRESHOLDS}; same nominal 480px size bins")
    if args.dry_run:
        print("Dry run completed successfully! No inference, training or reports created.")
        return

    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    out=OUTPUT if args.limit is None else OUTPUT.with_name(OUTPUT.name+"_smoke")
    if out.exists():
        out=out.with_name(f"{out.name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    out.mkdir(parents=True,exist_ok=False)
    overall,classes,errors,details,cases=[],[],[],[],[]
    start=time.perf_counter()
    for name in CHECKPOINTS:
        for size in RESOLUTIONS:
            a,b,c,d,e=evaluate_case(name,size,files,out,YOLO,cv2)
            overall.extend(a);classes.extend(b);errors.extend(c);details.extend(d);cases.append(e)
    require(len(overall)==48 and len(classes)==288 and len(errors)==336, "Incomplete sweep")
    require(len({c["ground_truth_annotations"] for c in cases})==1,"Case annotation counts differ")
    if args.limit is None:
        require(all(c["ground_truth_annotations"]==1744 for c in cases) and len(details)==34880,
                "Unexpected full-run GT counts")
        for r in classes:
            require(r["ground_truth"] == COUNTS[r["class_id"]], "Current class count differs")
    overall_index={case_key(r):r for r in overall}
    class_index={(*case_key(r),r["class_id"]):r for r in classes}
    fixed=[r for r in overall if r["threshold"]==FIXED]
    best=[max((r for r in overall if case_key(r)[:2]==(name,size)),key=rank)
          for name in CHECKPOINTS for size in RESOLUTIONS]
    effect=[]
    for size in RESOLUTIONS:
        a,b=overall_index["Day 20",size,FIXED],overall_index["Day 25",size,FIXED]
        for m in METRICS:
            effect.append(dict(evaluation_resolution=size,threshold=FIXED,metric=m,
                               day20_percent=a[m],day25_percent=b[m],change_percentage_points=round(b[m]-a[m],4)))
    sizes=size_summary(details)
    paired,crack=paired_transitions(details)
    require(len(sizes)==800 and len(paired)==40, "Incomplete size or paired summaries")
    for r in paired:
        s,t,g=r["evaluation_resolution"],r["threshold"],r["class_group"]
        for day,field in (("Day 20","day20_true_positives"),("Day 25","day25_true_positives")):
            v=overall_index[day,s,t] if g=="weak classes" else class_index[day,s,t,NAMES.index(g)]
            tp=v["weak_class_true_positives"] if g=="weak classes" else v["true_positives"]
            n=v["weak_class_ground_truth"] if g=="weak classes" else v["ground_truth"]
            require(r[field]==tp and r["ground_truth"]==n,"Paired recall totals differ")
    baseline=[] if args.limit is not None else baseline_rows(overall,classes,old_overall,old_classes)
    require(args.limit is not None or (len(baseline)==840 and len(crack)==1770),"Incomplete full-run checks")
    status="not_checked_smoke" if args.limit is not None else ("match" if all(r["match"] for r in baseline) else "different")
    require(all(digest(CHECKPOINTS[name])==value for name,value in hashes.items()),"Checkpoint changed during comparison")
    _,after_paths,after_labels=val_paths_and_hashes()
    require((after_paths,after_labels)==(path_hash,label_hash),"Validation changed during comparison")
    for filename,rows in (
        ("checkpoint_threshold_comparison.csv",overall),("per_class_threshold_comparison.csv",classes),
        ("error_type_comparison.csv",errors),("fixed_threshold_comparison.csv",fixed),
        ("fixed_threshold_effect.csv",effect),("best_operating_points.csv",best),
        ("ground_truth_details.csv",details),("size_stratified_recall.csv",sizes),
        ("paired_weak_class_summary.csv",paired),
    ):
        # The smoke test may contain no labels.
        if rows:
            write_csv(out/filename,rows)
    write_csv(out/"crack_paired_transitions.csv",crack,
              ["evaluation_resolution","threshold","image","gt_index","projected_area","projected_short_side",
               "small","thin","day20_event","day25_event","transition","day20_example","day25_example"])
    write_csv(out/"historical_baseline_check.csv",baseline,
              ["evaluation_resolution","threshold","group","class_id","metric","day21_count","day26_count","difference","match"])
    metadata=dict(day=26,dataset_split="validation",smoke_test=args.limit is not None,
                  thresholds=THRESHOLDS,detail_thresholds=DETAIL_THRESHOLDS,fixed_comparison_threshold=FIXED,
                  inference_confidence=.01,match_iou=MATCH_IOU,lower_iou=LOWER_IOU,nms_iou=NMS_IOU,
                  max_det=MAX_DET,device="cpu",ultralytics_version=ultralytics.__version__,pytorch_version=str(torch.__version__),
                  checkpoint_sha256=hashes,validation_manifest_sha256=path_hash,validation_label_sha256=label_hash,
                  day21_dir=str(args.day21_dir.resolve()),day25_dir=str(args.day25_dir.resolve()),cases=cases,
                  historical_baseline_check=dict(status=status,checks=len(baseline),
                     differences=sum(not r["match"] for r in baseline)),
                  geometry_projection=480,small_area_threshold=1024,thin_short_side_threshold=16,
                  elapsed_seconds=round(time.perf_counter()-start,2),
                  note="Pooled diagnostic scores from retained post-NMS boxes, not AP/mAP. Higher threshold filters "
                  "confidence > t; minimum uses retained predictions. Best tested F1 is validation-only selection. "
                  "Geometry groups are fixed nominal 480px bins, not physical damage size or COCO AP. "
                  "Paired matches compare the same GT; no statistical significance or production claims.")
    (out/"experiment_settings.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print("\n===== FIXED CONFIDENCE 0.25 =====")
    for r in fixed:
        print(f"{r['model']} / {r['evaluation_resolution']}px | TP {r['true_positives']} | FP {r['false_positives']} | "
              f"FN {r['false_negatives']} | P {r['precision_percent']:.2f}% | R {r['recall_percent']:.2f}% | "
              f"F1 {r['f1_percent']:.2f}% | Weak recall {r['weak_class_recall_percent']:.2f}%")
    print("\n===== BEST TESTED POOLED F1 =====")
    for r in best:
        print(f"{r['model']} / {r['evaluation_resolution']}px | Conf {r['threshold']:.2f} | "
              f"F1 {r['f1_percent']:.2f}% | Weak recall {r['weak_class_recall_percent']:.2f}%")
    print("\n===== CRACK RECALL AT 480PX =====")
    for t in DETAIL_THRESHOLDS:
        a,b=(class_index[name,480,t,2] for name in CHECKPOINTS)
        print(f"Conf {t:.2f} | Day 20 {a['true_positives']}/{a['ground_truth']} "
              f"({a['recall_percent']:.2f}%) | Day 25 {b['true_positives']}/{b['ground_truth']} "
              f"({b['recall_percent']:.2f}%) | crack FP {a['false_positives']} -> {b['false_positives']}")
    print(f"Historical Day 21 baseline check: {status} ({len(baseline)} count checks, "
          f"{sum(not r['match'] for r in baseline)} differences)")
    if status=="different":
        print("WARNING: Baseline reproduction differs; investigate before interpreting the experiment.")
    print(f"Reports saved to: {out}")
    print("Day 26 controlled class-aware confidence comparison completed successfully!")

if __name__=="__main__":
    main()
