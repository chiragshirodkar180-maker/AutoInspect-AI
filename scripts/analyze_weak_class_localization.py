"""AutoInspect AI — Day 33: report-only weak-class localization audit.

Revalidate full Day 32 reports using the existing Day 32 visualizer's
validation routines. Analyze assigned GT events, projected geometry,
stored pair overlap, policy transitions and TP/FP trade-offs.

No inference, training, threshold re-optimization, label/weight changes,
reserved TEST access, or output in --dry-run mode.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

TP = "true_positive"
CLASS = "classification_only"
LOC = "localization_only"
BOTH = "classification_and_localization"
MISS = "missed_ground_truth"
GT_EVENTS = (TP, CLASS, LOC, BOTH, MISS)
PAIRED = GT_EVENTS[:-1]
BASELINE = "best_global_f1"
FOCUS = ("Day 30", 480)
KEY = ("model", "evaluation_resolution", "policy")
GEOMETRY = ("small_and_thin", "small_only", "thin_only", "neither")
NAMES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")
COUNTS = (501, 728, 177, 135, 141, 62)
GROUPS = tuple((name, (i,)) for i, name in enumerate(NAMES)) + (
    ("weak classes", (0, 1, 2)), ("all classes", tuple(range(6))),
)
WEAK_GROUPS = GROUPS[:3] + (GROUPS[6],)
POLICIES = ("fixed_025", BASELINE, "crack_override", "classwise_f1", "pooled_f1_optimal")
CASES = tuple((m, s) for m in ("Day 20", "Day 25", "Day 30") for s in (320, 480))
KEYS = tuple((*c, p) for c in CASES for p in POLICIES)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pct(n, d):
    return round(100 * n / d, 4) if d else ""


def identity(k):
    return dict(zip(KEY, k))


def stratum(small, thin):
    return GEOMETRY[0 if small and thin else 1 if small else 2 if thin else 3]


def summaries(counts):
    total = sum(counts[e] for e in GT_EVENTS)
    tp = counts[TP]
    fn = total - tp
    return {
        "ground_truth": total, "true_positives": tp, "false_negatives": fn,
        "recall_percent": pct(tp, total),
        **{e: counts[e] for e in GT_EVENTS[1:]},
        "localization_involved": counts[LOC] + counts[BOTH],
        "classification_involved": counts[CLASS] + counts[BOTH],
        "paired_failure_count": counts[CLASS] + counts[LOC] + counts[BOTH],
        "localization_involved_percent_of_fn": pct(counts[LOC] + counts[BOTH], fn),
        "classification_involved_percent_of_fn": pct(counts[CLASS] + counts[BOTH], fn),
        "missed_percent_of_fn": pct(counts[MISS], fn),
    }


def paired_summary(values):
    # Values are assigned event overlaps; not best IoU across proposals.
    bins = [0, 0, 0, 0]
    for v in values:
        bins[0 if v < .25 else 1 if v < .50 else 2 if v < .75 else 3] += 1
    return dict(paired_count=len(values),
                overlap_lt_025=bins[0], overlap_025_to_lt_050=bins[1],
                overlap_050_to_lt_075=bins[2], overlap_075_to_100=bins[3],
                min_overlap=round(min(values), 6) if values else "",
                median_overlap=round(statistics.median(values), 6) if values else "",
                mean_overlap=round(statistics.mean(values), 6) if values else "",
                max_overlap=round(max(values), 6) if values else "")


def nondominated(point, candidates):
    """Maximize correct matches and minimize FP, among the five observed policies."""
    tp, fp = point
    return not any(t >= tp and f <= fp and (t > tp or f < fp) for t, f in candidates)


def read_details(run, data, original_events):
    require(len(original_events) == 7, "Unexpected Day 32 event vocabulary.")
    # Existing visualization orders true positive, classification, localization,
    # combined, extra-overlapping prediction, unmatched prediction, missed GT.
    native_tp, native_cls, native_loc, native_both, native_extra, native_unmatched, native_miss = original_events
    require(native_tp == "true_positive" and native_miss == "missed_ground_truth",
            "Unexpected Day 32 event order.")
    mapping = dict(zip((native_tp, native_cls, native_loc, native_both, native_miss), GT_EVENTS))
    records, objects = {}, {}
    actual_events = Counter()
    path = run / "ground_truth_policy_details.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = r["model"], int(r["evaluation_resolution"]), r["policy"]
            obj = r["image"], int(r["gt_index"])
            c = int(r["class_id"])
            e = mapping[r["event"]]
            area, short = float(r["projected_area"]), float(r["projected_short_side"])
            small, thin = int(r["small"]), int(r["thin"])
            require(k in KEYS and 0 <= c < 6 and r["class"].lower() == NAMES[c],
                    f"Unexpected GT class/case: {k}, {obj}")
            require((small, thin) == (int(area < 1024), int(short < 16)),
                    f"Geometry flag mismatch: {obj}")
            detail = (c, area, short, small, thin)
            require(objects.setdefault(obj, detail) == detail, f"GT identity changed: {obj}")
            require((*k, *obj) not in records, f"Duplicate GT detail: {k}, {obj}")
            overlap, conf, pred_class = None, None, ""
            if e in PAIRED:
                pred_class = r["paired_prediction_class"].lower()
                require(pred_class in NAMES, f"Missing assigned prediction class: {k}, {obj}")
                overlap = float(r["event_iou_or_overlap"])
                conf = float(r["paired_prediction_confidence"])
                threshold = float(r["paired_prediction_threshold"])
                require(all(math.isfinite(v) and 0 <= v <= 1 for v in (overlap, conf, threshold)),
                        f"Invalid assigned overlap/confidence: {k}, {obj}")
                require(abs(threshold - data.vectors[k][NAMES.index(pred_class)]) < 1e-8,
                        f"Prediction threshold differs: {k}, {obj}")
                require((pred_class == NAMES[c]) == (e in (TP, LOC)),
                        f"Assigned class and event disagree: {k}, {obj}")
            else:
                require(not r["paired_prediction_class"], f"Missed GT has assigned prediction: {k}, {obj}")
            records[*k, *obj] = (e, overlap, conf, pred_class)
            actual_events[*k, c, e] += 1
    require(len(records) == 52320 and len(objects) == 1744, "Incomplete full GT details.")
    require(tuple(sum(v[0] == c for v in objects.values()) for c in range(6)) == COUNTS,
            "Validation class denominators differ.")
    for k in KEYS:
        require(all((*k, *obj) in records for obj in objects), f"Missing objects: {k}")
        for c, n in enumerate(COUNTS):
            require(sum(actual_events[*k, c, e] for e in GT_EVENTS) == n
                    and actual_events[*k, c, TP] == data.C[*k, c]["true_positives"],
                    f"Class TP/GT reconciliation failed: {k}, {c}")
        for native, event in mapping.items():
            require(sum(actual_events[*k, c, event] for c in range(6)) == data.E[*k, native],
                    f"Event reconciliation failed: {k}, {event}")
    return records, objects


def analyze(records, objects, data):
    hist, geometry, overlap, confusion = Counter(), Counter(), defaultdict(list), Counter()
    case_objects = sorted(objects)
    for k in KEYS:
        for obj in case_objects:
            c, area, short, small, thin = objects[obj]
            e, v, conf, pred = records[*k, *obj]
            g = stratum(small, thin)
            for group, ids in GROUPS:
                if c in ids:
                    hist[*k, group, e] += 1
                    if group in {name for name, _ in WEAK_GROUPS}:
                        geometry[*k, group, g, e] += 1
                    if e in PAIRED:
                        overlap[*k, group, e].append(v)
            confusion[*k, c, pred or "unpaired_ground_truth"] += 1

    failure_rows, geom_rows, overlap_rows, confusion_rows = [], [], [], []
    tradeoff_rows, transition_rows, pattern_rows, pattern_summary = [], [], [], []
    for k in KEYS:
        ident = identity(k)
        for group, ids in GROUPS:
            h = {e: hist[*k, group, e] for e in GT_EVENTS}
            summary = summaries(h)
            cp = sum(data.C[*k, c]["true_positives"] for c in ids)
            fp = sum(data.C[*k, c]["false_positives"] for c in ids)
            fn = sum(data.C[*k, c]["false_negatives"] for c in ids)
            require((cp, fn) == (summary["true_positives"], summary["false_negatives"]),
                    f"Group totals failed: {k}, {group}")
            failure_rows.append({**ident, "class_group": group, **summary,
                                 "false_positives": fp, "precision_percent": pct(cp, cp+fp),
                                 "f1_percent": pct(2*cp, 2*cp+fp+fn)})
            for e in PAIRED:
                values = overlap[*k, group, e]
                require(len(values) == h[e], "Missing overlap records.")
                overlap_rows.append({**ident, "class_group": group, "event": e,
                                     **paired_summary(values)})
        for group, ids in WEAK_GROUPS:
            for g in GEOMETRY:
                h = {e: geometry[*k, group, g, e] for e in GT_EVENTS}
                geom_rows.append({**ident, "class_group": group, "geometry_stratum": g, **summaries(h)})
            require(sum(geometry[*k, group, g, e] for g in GEOMETRY for e in GT_EVENTS)
                    == sum(COUNTS[c] for c in ids), "Geometry denominator mismatch.")
        for c in range(6):
            for pred in (*NAMES, "unpaired_ground_truth"):
                n = confusion[*k, c, pred]
                confusion_rows.append({**ident, "gt_class": NAMES[c], "assigned_prediction_class": pred,
                                       "count": n, "percent_of_gt_class": pct(n, COUNTS[c])})
            require(sum(confusion[*k, c, pred] for pred in (*NAMES, "unpaired_ground_truth")) == COUNTS[c],
                    "Assigned-pair matrix denominator differs.")
        o = data.O[k]
        base = data.O[k[0], k[1], BASELINE]
        crack = (o["crack_true_positives"], o["crack_false_positives"])
        pooled = (o["true_positives"], o["false_positives"])
        alternatives = [data.O[k[0], k[1], p] for p in POLICIES]
        tradeoff_rows.append({**ident,
            **{f: o[f] for f in ("true_positives", "false_positives", "false_negatives",
                                "precision_percent", "recall_percent", "f1_percent", "macro_f1_percent",
                                "weak_class_recall_percent", "crack_true_positives", "crack_false_positives",
                                "crack_false_negatives", "crack_precision_percent",
                                "crack_recall_percent", "crack_f1_percent")},
            "crack_threshold": data.vectors[k][2],
            "delta_tp_vs_global": o["true_positives"] - base["true_positives"],
            "delta_fp_vs_global": o["false_positives"] - base["false_positives"],
            "delta_crack_tp_vs_global": crack[0] - base["crack_true_positives"],
            "delta_crack_fp_vs_global": crack[1] - base["crack_false_positives"],
            "pooled_tp_fp_nondominated": int(nondominated(pooled, [
                (a["true_positives"], a["false_positives"]) for a in alternatives])),
            "crack_tp_fp_nondominated": int(nondominated(crack, [
                (a["crack_true_positives"], a["crack_false_positives"]) for a in alternatives])),
        })

    for m, s in CASES:
        case = {"model": m, "evaluation_resolution": s}
        tallies, changes = Counter(), Counter()
        for obj in case_objects:
            c, area, short, small, thin = objects[obj]
            if c not in (0, 1, 2):
                continue
            g = stratum(small, thin)
            events = {p: records[m, s, p, *obj][0] for p in POLICIES}
            matched = sum(e == TP for e in events.values())
            status = "never_matched" if matched == 0 else "all_matched" if matched == len(POLICIES) else "some_matched"
            all_missed = all(e == MISS for e in events.values())
            pattern_rows.append({**case, "image": obj[0], "gt_index": obj[1], "class": NAMES[c],
                                 "class_id": c, "projected_area": area, "projected_short_side": short,
                                 "geometry_stratum": g, **{p + "_event": e for p, e in events.items()},
                                 "policies_matched": matched, "match_status": status,
                                 "missed_by_every_policy": int(all_missed)})
            for group in (NAMES[c], "weak classes"):
                for selected in (g, "all_geometry"):
                    tallies[group, selected, status] += 1
                    tallies[group, selected, "missed_by_every_policy"] += int(all_missed)
                for p in POLICIES:
                    if p != BASELINE:
                        changes[p, group, events[BASELINE], events[p]] += 1
        for group, ids in WEAK_GROUPS:
            for g in (*GEOMETRY, "all_geometry"):
                values = {status: tallies[group, g, status] for status in
                          ("never_matched", "some_matched", "all_matched")}
                n = sum(values.values())
                pattern_summary.append({**case, "class_group": group, "geometry_stratum": g,
                                        "ground_truth": n, **values,
                                        "missed_by_every_policy": tallies[group, g, "missed_by_every_policy"],
                                        "never_matched_percent": pct(values["never_matched"], n)})
            for p in POLICIES:
                if p == BASELINE:
                    continue
                total = 0
                for before in GT_EVENTS:
                    for after in GT_EVENTS:
                        n = changes[p, group, before, after]
                        total += n
                        transition_rows.append({**case, "baseline_policy": BASELINE, "policy": p,
                                                "class_group": group, "baseline_event": before,
                                                "candidate_event": after, "count": n})
                require(total == sum(COUNTS[c] for c in ids), "Transition denominator differs.")

    reports = {
        "class_failure_breakdown.csv": failure_rows,
        "weak_geometry_failure_breakdown.csv": geom_rows,
        "assigned_pair_overlap_summary.csv": overlap_rows,
        "assigned_gt_prediction_matrix.csv": confusion_rows,
        "policy_fp_recall_tradeoff.csv": tradeoff_rows,
        "weak_failure_event_transitions.csv": transition_rows,
        "weak_object_policy_patterns.csv": pattern_rows,
        "weak_policy_pattern_summary.csv": pattern_summary,
    }
    expected = (240, 480, 960, 1260, 30, 2400, 8436, 120)
    require(tuple(map(len, reports.values())) == expected, "Unexpected final report row counts.")
    return reports


def print_results(reports):
    failure = reports["class_failure_breakdown.csv"]
    tradeoffs = reports["policy_fp_recall_tradeoff.csv"]
    patterns = reports["weak_policy_pattern_summary.csv"]
    print("\n===== DAY 30 / 480PX WEAK-CLASS FAILURE PARTITION =====")
    print("Policy                    Class             GT    TP  Class   Loc  Both  Miss")
    for r in failure:
        if (r["model"], r["evaluation_resolution"]) == FOCUS and r["class_group"] in NAMES[:3]:
            print(f"{r['policy']:<25} {r['class_group']:<10}{r['ground_truth']:>7}"
                  f"{r['true_positives']:>6}{r[CLASS]:>7}{r[LOC]:>6}{r[BOTH]:>6}{r[MISS]:>6}")
    print("\n===== DAY 30 / 480PX CRACK FP-RECALL TRADE-OFF =====")
    for r in tradeoffs:
        if (r["model"], r["evaluation_resolution"]) == FOCUS:
            print(f"{r['policy']:<25} conf {r['crack_threshold']:.2f} | "
                  f"TP {r['crack_true_positives']:>3}/177 | FP {r['crack_false_positives']:>4} | "
                  f"recall {r['crack_recall_percent']:.2f}% | F1 {r['crack_f1_percent']:.2f}% | "
                  f"nondominated={r['crack_tp_fp_nondominated']}")
    print("\n===== DAY 30 / 480PX PERSISTENT FAILURES ACROSS FIVE POLICIES =====")
    for r in patterns:
        if (r["model"], r["evaluation_resolution"]) == FOCUS and r["geometry_stratum"] == "all_geometry":
            print(f"{r['class_group']:<15} never matched {r['never_matched']}/{r['ground_truth']} | "
                  f"missed GT in every policy {r['missed_by_every_policy']} | "
                  f"matched by all {r['all_matched']}")
    print("\n===== REPORT ROW COUNTS =====")
    for name, rows in reports.items():
        print(f"{name}: {len(rows):,}")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Full Day 32 verification directory")
    parser.add_argument("--plan-dir", type=Path)
    parser.add_argument("--day31-dir", type=Path)
    parser.add_argument("--day26-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Verify and calculate in memory; write nothing")
    args = parser.parse_args()
    # Import established verification routines, not detection/training entry points.
    import visualize_class_specific_confidence as prior
    run = (args.run_dir or prior.direct.OUTPUT).resolve()
    print("===== AUTOINSPECT AI - DAY 33 WEAK-CLASS LOCALIZATION AUDIT =====")
    snapshots = {run / f: digest(run / f) for f in prior.REPORTS}
    meta = prior.audit.read_json(run / "experiment_settings.json")
    require(meta.get("smoke_test") is False and meta.get("stage") == "direct_policy_verification",
            "Use full Day 32 verification output, not smoke or planning output.")
    plan = Path(args.plan_dir or meta["plan_dir"]).resolve()
    day31 = Path(args.day31_dir or meta["day31_dir"]).resolve()
    day26 = Path(args.day26_dir or meta["day26_dir"]).resolve()
    snapshots.update({plan / f: digest(plan / f) for f in prior.direct.PLAN_FILES})
    snapshots.update({day31 / f: digest(day31 / f) for f in prior.planner.SOURCE_FILES})
    source = prior.verify_sources(run, meta, plan, day31, day26)
    data = prior.validate_direct(run, meta, source)
    require(tuple(prior.MODELS) == tuple(dict.fromkeys(m for m, _ in CASES))
            and tuple(prior.SIZES) == (320, 480) and tuple(prior.POLICIES) == POLICIES
            and tuple(n.lower() for n in prior.NAMES) == NAMES
            and tuple(prior.COUNTS) == COUNTS and prior.BASELINE == BASELINE,
            "Day 32 model, policy or class definitions differ.")
    require(set(prior.GT_EVENTS) == {prior.EVENTS[i] for i in (0, 1, 2, 3, 6)},
            "Unexpected Day 32 GT event ordering.")
    print("Day 32 full direct reports and exact optimizer certificates verified.")
    print("Historical count agreement: 1,050 planned + 84 global = 1,134/1,134.")
    records, objects = read_details(run, data, tuple(prior.EVENTS))
    print(f"Verified {len(records):,} detailed GT events for {len(objects):,} unique annotations.")
    reports = analyze(records, objects, data)
    require(all(digest(p) == h for p, h in snapshots.items()), "Source reports changed during analysis.")
    print_results(reports)
    print("\nNo inference, training, label changes, weight changes or TEST evaluation.")
    if args.dry_run:
        print("Dry run completed successfully! No reports created.")
        return
    out = run.parent / "day33_weak_class_localization"
    if out.exists():
        out = out.with_name(out.name + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    info = {
        "day": 33, "stage": "report_only_weak_class_localization",
        "dataset_split": "validation", "original_validation_images": 810,
        "original_validation_annotations": 1744, "weak_annotation_count": 1406,
        "source_verification_dir": str(run), "source_plan_dir": str(plan),
        "source_day31_dir": str(day31), "source_day26_dir": str(day26),
        "source_sha256": {str(p): h for p, h in snapshots.items()},
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "validation_manifest_sha256": meta["validation_manifest_sha256"],
        "validation_label_sha256": meta["validation_label_sha256"],
        "policies": list(POLICIES), "model_resolution_cases": [list(c) for c in CASES],
        "match_iou": .50, "lower_diagnostic_iou": .10,
        "geometry_projection": 480, "small_area_threshold": 1024, "thin_short_side_threshold": 16,
        "ground_truth_events": list(GT_EVENTS), "source_event_order": list(prior.EVENTS),
        "source_count_checks": {"planned": 1050, "historical_global": 84, "differences": 0},
        "new_inference_calls": 0, "training_performed": False, "test_evaluated": False,
        "independent_test_result": False, "thresholds_changed": False,
        "report_rows": {name: len(rows) for name, rows in reports.items()},
        "limitations": [
            "Assigned pair overlap is not best proposal IoU or counterfactual rematching at another IoU.",
            "Unpaired GT events cannot distinguish suppressed, below-threshold, and absent predictions.",
            "Assigned GT-prediction matrix excludes prediction-only false positives; class FP counts include them.",
            "Localization-involved and classification-involved overlap on combined events.",
            "Policy patterns describe the same objects on the same validation data, not independent trials.",
            "Nondominance is limited to the five verified policies for the same model/resolution.",
            "Geometry is nominal 480px projection, not physical damage size.",
            "No statistical significance or generalization claim; no policy promoted.",
        ],
    }
    # Stage output separately; do not overwrite an existing completed run.
    with TemporaryDirectory(prefix=".day33_", dir=out.parent) as temp:
        staged = Path(temp) / "reports"
        staged.mkdir()
        for name, rows in reports.items():
            write_csv(staged / name, rows)
        info["report_sha256"] = {name: digest(staged / name) for name in reports}
        (staged / "experiment_settings.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        require(all(digest(p) == h for p, h in snapshots.items()), "Source reports changed before output.")
        require(not out.exists(), f"Output already exists: {out}")
        staged.rename(out)
    print(f"Reports saved: {out}")
    print("Day 33 weak-class localization audit completed successfully.")


if __name__ == "__main__":
    main()
