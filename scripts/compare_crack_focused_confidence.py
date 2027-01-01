"""AutoInspect AI - Day 31: three-checkpoint fixed-confidence diagnostics.

Repeat the exact Day 26 single-image inference and matching protocol for
Day 20, Day 25 and Day 30 at 320/480px on the original validation split.
No training or reserved-test inference. Reports go to a new directory.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import compare_class_aware_confidence as previous
import compare_crack_focused_training as comparison
import visualize_crack_focused_training as day30_charts
from evaluate_confidence_thresholds import score

ROOT = comparison.ROOT
EVAL = comparison.EVALUATION
DAY26 = EVAL / "day26_class_aware_confidence"
DAY30 = comparison.OUTPUT
OUTPUT = EVAL / "day31_crack_focused_confidence"
CHECKPOINTS = {
    item["model"]: comparison.TRAINING / item["profile"] / "weights/best.pt"
    for item in comparison.CHECKPOINTS
}
MODELS = tuple(CHECKPOINTS)
PAIRS = (("Day 20", "Day 25"), ("Day 20", "Day 30"), ("Day 25", "Day 30"))
RESOLUTIONS = previous.RESOLUTIONS
THRESHOLDS = previous.THRESHOLDS
DETAIL_THRESHOLDS = previous.DETAIL_THRESHOLDS
FIXED = previous.FIXED
COUNTS = previous.COUNTS
NAMES = previous.NAMES
COUNT_KEYS = previous.COUNT_KEYS
METRICS = previous.METRICS
WEAK = previous.WEAK
GT_EVENTS = previous.GT_EVENTS
STRATA = ("small_and_thin", "small_only", "thin_only", "neither")
require = comparison.require
digest = comparison.digest
read_json = previous.read_json
read_csv = previous.read_csv
write_csv = previous.write_csv
case_key = previous.case_key

assert MODELS == ("Day 20", "Day 25", "Day 30")


@contextmanager
def day26_protocol():
    """Reuse the exact prior evaluator and size summarizer.

    The previous module looks up checkpoint paths by name in a global
    dictionary. Extend that dictionary only in this Python process, then
    restore it; no historical script or report is edited.
    """
    original = previous.CHECKPOINTS
    previous.CHECKPOINTS = dict(CHECKPOINTS)
    try:
        yield
    finally:
        previous.CHECKPOINTS = original


def index_counts(rows, models, per_class=False, expected_counts=COUNTS):
    result = {}
    for row in rows:
        key = case_key(row)
        if per_class:
            c = int(row["class_id"])
            require(0 <= c < len(NAMES) and row["class"] == NAMES[c],
                    f"Unexpected class for {key}")
            key += (c,)
        require(key not in result, f"Duplicate diagnostic row: {key}")
        counts = previous.old_counts(row)
        n = expected_counts[key[3]] if per_class else sum(expected_counts)
        require(counts["ground_truth"] == n, f"Ground truth count differs: {key}")
        calculated = score(counts["true_positives"], counts["false_positives"],
                           counts["false_negatives"])
        for field in ("precision_percent", "recall_percent", "f1_percent"):
            require(abs(float(row[field]) - calculated[field]) <= .00005,
                    f"Invalid saved {field}: {key}")
        result[key] = counts
    expected = {(m, s, t, c) for m in models for s in RESOLUTIONS
                for t in THRESHOLDS for c in range(6)} if per_class else {
                    (m, s, t) for m in models for s in RESOLUTIONS for t in THRESHOLDS}
    require(set(result) == expected, "Missing or unexpected diagnostic rows")
    return result


def validate_tables(overall, classes, models, counts=COUNTS):
    oi = index_counts(overall, models, expected_counts=counts)
    ci = index_counts(classes, models, True, counts)
    for key, r in oi.items():
        require(all(r[k] == sum(ci[(*key, c)][k] for c in range(6)) for k in COUNT_KEYS),
                f"Pooled counts do not match per-class counts: {key}")
    for r in overall:
        key = case_key(r)
        n = sum(ci[(*key, c)]["ground_truth"] for c in WEAK)
        tp = sum(ci[(*key, c)]["true_positives"] for c in WEAK)
        require(int(r["weak_class_ground_truth"]) == n
                and int(r["weak_class_true_positives"]) == tp
                and abs(float(r["weak_class_recall_percent"]) -
                        (round(100*tp/n, 4) if n else 0.0)) <= .00005,
                f"Weak-class pooled counts differ: {key}")
    return oi, ci


def load_day26(folder, hashes, manifest_hash, label_hash, torch_version, ultra_version):
    meta = read_json(folder / "experiment_settings.json")
    expected = dict(day=26, dataset_split="validation", smoke_test=False,
                    inference_confidence=THRESHOLDS[0], match_iou=previous.MATCH_IOU,
                    lower_iou=previous.LOWER_IOU, nms_iou=previous.NMS_IOU,
                    max_det=previous.MAX_DET, device="cpu",
                    fixed_comparison_threshold=FIXED, geometry_projection=480,
                    small_area_threshold=1024, thin_short_side_threshold=16,
                    ultralytics_version=ultra_version, pytorch_version=torch_version,
                    validation_manifest_sha256=manifest_hash,
                    validation_label_sha256=label_hash,
                    checkpoint_sha256={m: hashes[m] for m in MODELS[:2]})
    for k, v in expected.items():
        require(meta.get(k) == v, f"Day 26 experiment setting differs: {k}")
    require(tuple(meta["thresholds"]) == THRESHOLDS
            and tuple(meta["detail_thresholds"]) == DETAIL_THRESHOLDS,
            "Day 26 threshold settings differ")
    historical = meta["historical_baseline_check"]
    require(historical["status"] == "match" and historical["checks"] == 840
            and historical["differences"] == 0,
            "Day 26 did not reconcile against Day 21")
    cases = meta["cases"]
    require(len(cases) == 4 and
            {(r["model"], int(r["evaluation_resolution"])) for r in cases}
            == {(m, s) for m in MODELS[:2] for s in RESOLUTIONS},
            "Day 26 case identities differ")
    for r in cases:
        require(r["images_analyzed"] == 810 and r["ground_truth_annotations"] == 1744
                and r["checkpoint"].replace("\\", "/") ==
                CHECKPOINTS[r["model"]].relative_to(ROOT).as_posix(),
                "Day 26 case data/checkpoint identity differs")
    o, c = validate_tables(read_csv(folder/"checkpoint_threshold_comparison.csv"),
                           read_csv(folder/"per_class_threshold_comparison.csv"),
                           MODELS[:2])
    return o, c


def verify_inputs(args):
    import torch
    import ultralytics

    report, val, full, loaded, old_report, _, protected = comparison.verify_inputs(args.day25_dir)
    meta = read_json(args.day30_dir / "experiment_settings.json")
    # Also reconcile the Day 30 saved metric tables, effects and historical checks.
    *_, matched, max_delta = day30_charts.load_reports(args.day30_dir)
    require(matched and meta.get("historical_baseline_match") is True,
            "Day 30 historical AP metric checks did not match")
    require(meta.get("validation_manifest_sha256") == report["validation_manifest_sha256"]
            and meta.get("validation_label_sha256") == report["validation_label_sha256"],
            "Day 30 validation identity differs")
    hashes = {}
    for name, path in CHECKPOINTS.items():
        saved = meta["checkpoints"][name]
        require(saved["path"].replace("\\", "/") == path.relative_to(ROOT).as_posix(),
                f"Day 30 saved {name} checkpoint path differs")
        hashes[name] = digest(path)
        require(hashes[name] == saved["sha256"], f"Checkpoint hash differs: {name}")
    require(ultralytics.__version__ == meta["ultralytics_version"] == "8.4.251"
            and str(torch.__version__) == meta["pytorch_version"] == "2.16.0+cpu",
            "Installed versions differ from controlled runs")
    # Keep exactly the historical flat, sorted single-image evaluation order.
    files = sorted(p for p in previous.IMAGES.iterdir()
                   if p.is_file() and p.suffix.lower() in previous.IMAGE_EXTENSIONS)
    require(len(files) == 810 and len({p.stem for p in files}) == 810
            and {p.resolve() for p in files} == set(val),
            "Validation image set differs from Day 26")
    counts = Counter(g.class_id for p in files for g in previous.read_ground_truth(
        previous.LABELS / (p.stem + ".txt"), 1, 1))
    require(tuple(counts[i] for i in range(6)) == COUNTS,
            "Historical ground truth classification totals differ")
    historical_o, historical_c = load_day26(
        args.day26_dir, hashes, report["validation_manifest_sha256"],
        report["validation_label_sha256"], str(torch.__version__), ultralytics.__version__)
    # Snapshot all directly consumed historical reports and checkpoints.
    extra = [args.day26_dir / n for n in (
        "experiment_settings.json", "checkpoint_threshold_comparison.csv",
        "per_class_threshold_comparison.csv")]
    extra += [args.day30_dir / n for n in (
        "experiment_settings.json", "checkpoint_crack_focused_comparison.csv",
        "checkpoint_per_class_comparison.csv", "crack_focused_training_effect.csv",
        "historical_baseline_check.csv")]
    protected.update({str(p): digest(p) for p in extra})
    require(args.limit is None or 0 < args.limit < len(files),
            "--limit must be 1 through 809 for a smoke test")
    print(f"Day 30 metric reports: verified (116 checks; max delta {max_delta:.6f} pp).")
    print("Day 26 settings, all 48 overall and 288 class rows: verified.")
    print("All three checkpoint hashes and validation path/label identity: verified.")
    return (files if args.limit is None else files[:args.limit], hashes, report,
            historical_o, historical_c, full, loaded, val, old_report, protected)


def baseline_rows(oi, ci, historical_o, historical_c):
    rows = []
    for scope, new, old in (("overall", oi, historical_o), ("class", ci, historical_c)):
        for key, counts in sorted(old.items()):
            for metric in COUNT_KEYS:
                a, b = counts[metric], new[key][metric]
                rows.append(dict(model=key[0], evaluation_resolution=key[1],
                                 threshold=key[2], scope=scope,
                                 class_id=key[3] if scope=="class" else "",
                                 metric=metric, day26_count=a, day31_count=b,
                                 difference=b-a, match=int(a==b)))
    require(len(rows) == 1680, "Expected 1680 historical count checks")
    return rows


def gt_key(row):
    return (row["evaluation_resolution"], row["threshold"], row["image"], row["gt_index"])


def paired_transitions(details, class_index, overall_index):
    index = {}
    for r in details:
        if r["class_id"] not in WEAK:
            continue
        key = (r["model"], *gt_key(r))
        require(key not in index, "Duplicate weak-class GT row")
        index[key] = r
    identities = {k[1:] for k in index if k[0] == MODELS[0]}
    require(all({k[1:] for k in index if k[0] == m} == identities for m in MODELS),
            "Paired GT identities differ between checkpoints")
    matched = Counter()
    crack = []
    patterns = Counter()
    for size, threshold, image, idx in sorted(identities):
        key = (size, threshold, image, idx)
        all_rows = [index[(m, *key)] for m in MODELS]
        first = all_rows[0]
        for r in all_rows[1:]:
            require(all(first[k] == r[k] for k in (
                "class_id", "image_width", "image_height", "projected_area",
                "projected_short_side", "small", "thin")), "Paired GT geometry differs")
        state = tuple(r["event"] == "true_positive" for r in all_rows)
        for group in (first["class"], "weak classes"):
            patterns[size, threshold, group, *state] += 1
        for before, after in PAIRS:
            a, b = index[(before, *key)], index[(after, *key)]
            x, y = a["event"]=="true_positive", b["event"]=="true_positive"
            transition = "both_matched" if x and y else (
                "baseline_only" if x else "candidate_only" if y else "neither_matched")
            for group in (a["class"], "weak classes"):
                matched[before, after, size, threshold, group, transition] += 1
            if a["class_id"] == 2:
                crack.append(dict(baseline_model=before, candidate_model=after,
                                  evaluation_resolution=size, threshold=threshold, image=image,
                                  gt_index=idx, projected_area=a["projected_area"],
                                  projected_short_side=a["projected_short_side"], small=a["small"],
                                  thin=a["thin"], baseline_event=a["event"],
                                  candidate_event=b["event"], transition=transition,
                                  baseline_example=a["example_image"],
                                  candidate_example=b["example_image"]))
    groups = ("dent", "scratch", "crack", "weak classes")
    summary, pattern_rows = [], []
    for size in RESOLUTIONS:
        for t in DETAIL_THRESHOLDS:
            for group in groups:
                # All eight mutually exclusive across-model recovery patterns.
                from itertools import product
                for state in product((False, True), repeat=3):
                    pattern_rows.append(dict(evaluation_resolution=size, threshold=t,
                        class_group=group, day20_matched=int(state[0]), day25_matched=int(state[1]),
                        day30_matched=int(state[2]), count=patterns[size, t, group, *state]))
                for before, after in PAIRS:
                    c = {s: matched[before, after, size, t, group, s] for s in (
                        "both_matched", "baseline_only", "candidate_only", "neither_matched")}
                    n, a, b = sum(c.values()), c["both_matched"]+c["baseline_only"], (
                        c["both_matched"]+c["candidate_only"])
                    for m, tp in ((before, a), (after, b)):
                        if group=="weak classes":
                            row = overall_index[m, size, t]
                            k, total = int(row["weak_class_true_positives"]), int(row["weak_class_ground_truth"])
                        else:
                            row = class_index[m, size, t, NAMES.index(group)]
                            k, total = int(row["true_positives"]), int(row["ground_truth"])
                        require((tp, n)==(k, total), "Paired transition totals differ")
                    summary.append(dict(baseline_model=before, candidate_model=after,
                                        evaluation_resolution=size, threshold=t, class_group=group,
                                        ground_truth=n, **c, baseline_true_positives=a,
                                        candidate_true_positives=b, net_tp_change=b-a))
    return summary, crack, pattern_rows


def exclusive_crack_geometry(details, class_index):
    rows = []
    for m in MODELS:
        for size in RESOLUTIONS:
            for t in DETAIL_THRESHOLDS:
                group = [r for r in details if case_key(r)==(m,size,t) and r["class_id"]==2]
                buckets = {s: [] for s in STRATA}
                for r in group:
                    s = "small_and_thin" if r["small"] and r["thin"] else (
                        "small_only" if r["small"] else "thin_only" if r["thin"] else "neither")
                    buckets[s].append(r)
                total_tp = 0
                for s, items in buckets.items():
                    h = Counter(r["event"] for r in items)
                    n, tp = len(items), h["true_positive"]
                    require(sum(h[k] for k in GT_EVENTS)==n, "Unrecognized GT event")
                    total_tp += tp
                    rows.append(dict(model=m, evaluation_resolution=size, threshold=t, stratum=s,
                                     ground_truth=n, true_positives=tp, false_negatives=n-tp,
                                     recall_percent=round(100*tp/n,4) if n else "",
                                     **{k:h[k] for k in GT_EVENTS[1:]}))
                expected = class_index[m,size,t,2]
                require(len(group)==expected["ground_truth"] and total_tp==expected["true_positives"],
                        "Exclusive geometry totals differ")
    return rows


def fixed_effects(oi, ci):
    rows = []
    for before, after in PAIRS:
        for size in RESOLUTIONS:
            for scope, a, b, fields in [
                ("all", oi[before,size,FIXED], oi[after,size,FIXED], METRICS),
                *[(name, ci[before,size,FIXED,c], ci[after,size,FIXED,c],
                   ("precision_percent","recall_percent","f1_percent")) for c,name in enumerate(NAMES)]
            ]:
                for f in fields:
                    rows.append(dict(baseline_model=before, candidate_model=after,
                                     evaluation_resolution=size, threshold=FIXED, scope=scope,
                                     metric=f, baseline_percent=a[f], candidate_percent=b[f],
                                     change_percentage_points=round(b[f]-a[f],4)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Verify inputs; no inference or reports")
    p.add_argument("--limit", type=int, help="Smoke test using first N sorted validation images")
    p.add_argument("--day25-dir", type=Path, default=comparison.DAY25)
    p.add_argument("--day26-dir", type=Path, default=DAY26)
    p.add_argument("--day30-dir", type=Path, default=DAY30)
    args = p.parse_args()
    if args.dry_run and args.limit is not None:
        p.error("Use --dry-run or --limit, not both")
    for key in ("day25_dir","day26_dir","day30_dir"):
        setattr(args, key, getattr(args,key).resolve())
    print("===== AUTOINSPECT AI - DAY 31 CRACK-FOCUSED CONFIDENCE DIAGNOSTICS =====")
    (files, hashes, report, historical_o, historical_c, full, loaded, val, old_report,
     protected) = verify_inputs(args)
    smoke = args.limit is not None
    print(f"Models: {' / '.join(MODELS)} | Resolutions: {RESOLUTIONS}")
    print(f"Images per case: {len(files)} | Six cases | Inference calls: {6*len(files)}")
    print(f"Thresholds: {THRESHOLDS}")
    print(f"Match IoU: {previous.MATCH_IOU:.2f} | NMS IoU: {previous.NMS_IOU:.2f} | "
          f"Detailed GT thresholds: {DETAIL_THRESHOLDS}")
    print("Same nominal 480px geometry bins; no training or TEST evaluation.")
    if args.dry_run:
        print("Dry run completed successfully! No inference or reports created.")
        return

    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    comparison.verify_protected(protected)
    out = OUTPUT.with_name(OUTPUT.name+"_smoke") if smoke else OUTPUT
    if out.exists():
        out = out.with_name(f"{out.name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    overall, classes, errors, details, cases = [], [], [], [], []
    with day26_protocol():
        for name in MODELS:
            for size in RESOLUTIONS:
                a,b,c,d,e = previous.evaluate_case(name,size,files,out,YOLO,cv2)
                overall.extend(a); classes.extend(b); errors.extend(c)
                details.extend(d); cases.append(e)
        sizes = previous.size_summary(details)
    require(len(overall)==72 and len(classes)==432 and len(errors)==504,
            "Incomplete three-checkpoint confidence sweep")
    require(len(sizes)==1200 and len(cases)==6, "Incomplete geometry/case summaries")
    observed = Counter(g.class_id for path in files for g in previous.read_ground_truth(
        previous.LABELS / (path.stem+".txt"),1,1))
    counts = tuple(observed[c] for c in range(6))
    require(smoke or counts==COUNTS, "Original full validation totals differ")
    require(len(details)==sum(counts)*6*len(DETAIL_THRESHOLDS), "Missing detailed GT assignments")
    require(all(r["ground_truth_annotations"]==sum(counts) for r in cases), "Case GT totals differ")
    oi_counts, ci_counts = validate_tables(overall, classes, MODELS, counts)
    oi = {case_key(r):r for r in overall}
    ci = {(*case_key(r),r["class_id"]):r for r in classes}
    fixed = [r for r in overall if r["threshold"]==FIXED]
    best = [max((r for r in overall if case_key(r)[:2]==(m,s)),key=previous.rank)
            for m in MODELS for s in RESOLUTIONS]
    best_crack = [max((r for r in classes if case_key(r)[:2]==(m,s) and r["class_id"]==2),
                      key=previous.rank) for m in MODELS for s in RESOLUTIONS]
    effect = fixed_effects(oi,ci)
    paired, crack, patterns = paired_transitions(details,ci,oi)
    geom = exclusive_crack_geometry(details,ci)
    require(len(paired)==120 and len(crack)==counts[2]*2*5*3 and len(patterns)==320
            and len(geom)==120 and len(effect)==132, "Incomplete pair/geometry/effect summaries")
    baseline = [] if smoke else baseline_rows(oi_counts,ci_counts,historical_o,historical_c)
    status = "not_checked_smoke" if smoke else (
        "match" if all(r["match"] for r in baseline) else "different")
    comparison.verify_protected(protected)
    require(all(digest(path)==hashes[m] for m,path in CHECKPOINTS.items()),
            "Checkpoint changed during diagnostics")
    after = comparison.day30.verify_labels(full,loaded,val,old_report)
    require(all(report[k]==v for k,v in after.items()), "Original or selected label hashes changed")
    _, after_paths, after_labels = previous.val_paths_and_hashes()
    require(after_paths==report["validation_manifest_sha256"] and
            after_labels==report["validation_label_sha256"], "Validation identity changed")

    for filename, rows in (
        ("checkpoint_threshold_comparison.csv",overall),
        ("per_class_threshold_comparison.csv",classes),
        ("error_type_comparison.csv",errors),
        ("fixed_threshold_comparison.csv",fixed),
        ("fixed_threshold_effect.csv",effect),
        ("best_operating_points.csv",best),
        ("best_crack_operating_points.csv",best_crack),
        ("size_stratified_recall.csv",sizes),
        ("crack_geometry_recall.csv",geom),
        ("paired_weak_class_summary.csv",paired),
        ("three_model_match_patterns.csv",patterns),
    ):
        write_csv(out/filename,rows)
    if details:
        write_csv(out/"ground_truth_details.csv",details)
    write_csv(out/"crack_paired_transitions.csv",crack, [
        "baseline_model","candidate_model","evaluation_resolution","threshold","image","gt_index",
        "projected_area","projected_short_side","small","thin","baseline_event","candidate_event",
        "transition","baseline_example","candidate_example"])
    write_csv(out/"historical_baseline_check.csv",baseline, [
        "model","evaluation_resolution","threshold","scope","class_id","metric","day26_count",
        "day31_count","difference","match"])
    metadata = dict(day=31,dataset_split="validation",smoke_test=smoke,
        models=list(MODELS),evaluation_resolutions=RESOLUTIONS,thresholds=THRESHOLDS,
        detail_thresholds=DETAIL_THRESHOLDS,fixed_comparison_threshold=FIXED,
        inference_confidence=THRESHOLDS[0],match_iou=previous.MATCH_IOU,
        lower_iou=previous.LOWER_IOU,nms_iou=previous.NMS_IOU,max_det=previous.MAX_DET,
        device="cpu",ultralytics_version=ultralytics.__version__,pytorch_version=str(torch.__version__),
        checkpoint_sha256=hashes,validation_manifest_sha256=report["validation_manifest_sha256"],
        validation_label_sha256=report["validation_label_sha256"],geometry_projection=480,
        small_area_threshold=1024,thin_short_side_threshold=16,
        original_validation_images=810,original_validation_annotations=1744,
        evaluated_images=len(files),evaluated_annotations=sum(counts),
        evaluated_class_counts=dict(zip(NAMES,counts)),cases=cases,
        day25_dir=str(args.day25_dir),day26_dir=str(args.day26_dir),day30_dir=str(args.day30_dir),
        historical_baseline_check=dict(status=status,checks=len(baseline),
            differences=sum(not r["match"] for r in baseline)),
        protected_input_files_unchanged=True,label_hashes_unchanged=True,
        elapsed_seconds=round(time.perf_counter()-started,2),
        note="Day 26 diagnostic matcher and single-image post-NMS filtering reused. "
             "One inference per image per case at .01; later thresholds retain confidence > t. "
             "Pooled diagnostic metrics are not AP/mAP. Geometry bins use nominal 480px projection, "
             "not physical damage dimensions. Best tested F1 is validation-only selection. "
             "Single seed; paired changes are descriptive, not statistical significance. "
             "Reserved test split not evaluated; smoke outputs are not full evaluation.")
    with (out/"experiment_settings.json").open("x",encoding="utf-8") as f:
        json.dump(metadata,f,indent=2)
        f.write("\n")
    print("\n===== FIXED CONFIDENCE 0.25 =====")
    for r in fixed:
        print(f"{r['model']} / {r['evaluation_resolution']}px | TP {r['true_positives']} | "
              f"FP {r['false_positives']} | FN {r['false_negatives']} | "
              f"P {r['precision_percent']:.2f}% | R {r['recall_percent']:.2f}% | "
              f"F1 {r['f1_percent']:.2f}% | Weak recall {r['weak_class_recall_percent']:.2f}%")
    print("\n===== BEST TESTED POOLED F1 =====")
    for r in best:
        print(f"{r['model']} / {r['evaluation_resolution']}px | Conf {r['threshold']:.2f} | "
              f"F1 {r['f1_percent']:.2f}% | Weak recall {r['weak_class_recall_percent']:.2f}%")
    print("\n===== CRACK RECALL AND FALSE POSITIVES AT 480PX =====")
    for t in DETAIL_THRESHOLDS:
        print(f"Conf {t:.2f} | " + " | ".join(
            f"{m}: {ci[m,480,t,2]['true_positives']}/{ci[m,480,t,2]['ground_truth']} TP, "
            f"{ci[m,480,t,2]['false_positives']} FP" for m in MODELS))
    print("\n===== BEST TESTED CRACK F1 =====")
    for r in best_crack:
        print(f"{r['model']} / {r['evaluation_resolution']}px | Conf {r['threshold']:.2f} | "
              f"Crack F1 {r['f1_percent']:.2f}% | Recall {r['recall_percent']:.2f}%")
    print(f"Historical Day 26 count check: {status} ({len(baseline)} checks, "
          f"{sum(not r['match'] for r in baseline)} differences).")
    if status=="different":
        print("WARNING: Historical counts differ; investigate before interpreting gains.")
    print(f"Reports saved: {out}")
    print("Smoke test completed; not a full evaluation." if smoke else
          "Day 31 controlled confidence diagnostics completed. No labels or weights changed.")


if __name__ == "__main__":
    main()
