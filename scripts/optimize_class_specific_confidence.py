"""AutoInspect AI — Day 32: class-specific confidence policy planning.

Use the full, verified Day 31 post-NMS confidence sweep to calculate mixed
threshold policies. All candidate counts refer to the SAME validation images.
Correct-class, confidence-ordered first-stage matching is class separable;
error-type assignments are not. This script is table-derived, not fresh
inference, and does not measure mixed-policy error types or test performance.

Usage from project root:
    python scripts/optimize_class_specific_confidence.py --dry-run
    python scripts/optimize_class_specific_confidence.py
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/processed/evaluation/day32_class_specific_confidence_plan"
DEFAULT_DAY31 = ROOT / "data/processed/evaluation/day31_crack_focused_confidence"
POLICIES = (
    "fixed_025",
    "best_global_f1",
    "crack_override",
    "classwise_f1",
    "pooled_f1_optimal",
)
SOURCE_FILES = (
    "experiment_settings.json",
    "checkpoint_threshold_comparison.csv",
    "per_class_threshold_comparison.csv",
    "error_type_comparison.csv",
    "fixed_threshold_comparison.csv",
    "fixed_threshold_effect.csv",
    "best_operating_points.csv",
    "best_crack_operating_points.csv",
    "size_stratified_recall.csv",
    "crack_geometry_recall.csv",
    "paired_weak_class_summary.csv",
    "three_model_match_patterns.csv",
    "ground_truth_details.csv",
    "crack_paired_transitions.csv",
    "historical_baseline_check.csv",
)
COUNT_KEYS = ("ground_truth", "predictions", "true_positives",
              "false_positives", "false_negatives")
POLICY_DESCRIPTION = {
    "fixed_025": "All classes use confidence 0.25.",
    "best_global_f1": "Best tested common threshold for pooled F1 (Day 31 grid).",
    "crack_override": "Best global F1 threshold except crack uses its own best F1 threshold.",
    "classwise_f1": "Each class independently maximizes its own F1 on the grid (macro-F1 optimum).",
    "pooled_f1_optimal": "Exact discrete pooled-F1 optimum over all independent class threshold choices.",
}


class Option(NamedTuple):
    threshold: float
    gt: int
    tp: int
    fp: int

    @property
    def pred(self):
        return self.tp + self.fp

    @property
    def f1(self):
        return Fraction(2 * self.tp, self.gt + self.pred) if self.gt + self.pred else Fraction(0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pooled_ratio(options):
    n = 2 * sum(o.tp for o in options)
    d = sum(o.gt + o.pred for o in options)
    return Fraction(n, d) if d else Fraction(0)


def pooled_optimum(groups):
    """Exact finite-grid fractional optimization using integer arithmetic.

    For a trial ratio q=n/d, maximize 2*TP*d - n*(GT+pred)
    independently for each class (GT is fixed). The sum is the exact
    maximum residual. A zero residual certifies global optimality on the
    specified Cartesian grid; positive residual strictly improves q.
    No exhaustive 12**6 enumeration or floating-point tie is required.
    For residual ties prefer more TP, then the larger threshold.
    """
    require(bool(groups) and all(groups), "Missing class options")
    require(all(len({o.gt for o in g}) == 1 for g in groups),
            "GT must be constant within each class")
    require(all(o.gt >= o.tp >= 0 and o.fp >= 0 for g in groups for o in g),
            "Invalid candidate counts")
    require(sum(g[0].gt for g in groups) > 0, "No ground truth")
    q = Fraction(0)
    trace = []
    seen = set()
    while True:
        require(q not in seen, "Repeated fractional optimizer state")
        seen.add(q)
        n, d = q.numerator, q.denominator
        selected = tuple(max(g, key=lambda o: (
            2 * o.tp * d - n * (o.gt + o.pred), o.tp, o.threshold
        )) for g in groups)
        residual = sum(2 * o.tp * d - n * (o.gt + o.pred) for o in selected)
        result = pooled_ratio(selected)
        trace.append({
            "iteration": len(trace) + 1,
            "trial_ratio_numerator": n,
            "trial_ratio_denominator": d,
            "maximum_integer_residual": residual,
            "selected_ratio_numerator": result.numerator,
            "selected_ratio_denominator": result.denominator,
            "selected_pooled_f1_percent": round(float(result * 100), 4),
        })
        require(residual >= 0, "Negative residual: previous ratio should be feasible")
        if residual == 0:
            require(result == q, "Invalid optimality certificate")
            return selected, trace
        require(result > q, "Optimizer failed to improve")
        q = result


def select_policies(groups, thresholds, fixed, crack_id=2):
    """Return policy options, plus exact optimizer trace."""
    require(all(tuple(o.threshold for o in group) == tuple(thresholds)
                for group in groups), "Nonuniform threshold grid")
    common = [tuple(group[i] for group in groups) for i in range(len(thresholds))]
    baseline = common[thresholds.index(fixed)]
    best_global = max(common, key=lambda opts: (pooled_ratio(opts), opts[0].threshold))
    standalone = tuple(max(g, key=lambda o: (o.f1, o.threshold)) for g in groups)
    override = tuple(standalone[c] if c == crack_id else o
                     for c, o in enumerate(best_global))
    optimum, trace = pooled_optimum(groups)
    chosen = dict(zip(POLICIES, (baseline, best_global, override, standalone, optimum)))
    require(all(pooled_ratio(v) <= pooled_ratio(optimum) for v in chosen.values()),
            "Optimizer certificate contradicts a feasible policy")
    require(all(standalone[c].f1 >= opts[c].f1
                for opts in chosen.values() for c in range(len(groups))),
            "Classwise optimum contradicts a feasible policy")
    return chosen, trace


def metrics(options, score, weak):
    total = score(sum(o.tp for o in options),
                  sum(o.fp for o in options),
                  sum(o.gt - o.tp for o in options))
    weak_gt = sum(options[c].gt for c in weak)
    weak_tp = sum(options[c].tp for c in weak)
    return {
        **total,
        "macro_f1_percent": round(float(sum((o.f1 for o in options), Fraction(0))
                                        * 100 / len(options)), 4),
        "weak_class_true_positives": weak_tp,
        "weak_class_ground_truth": weak_gt,
        "weak_class_recall_percent": round(100 * weak_tp / weak_gt, 4) if weak_gt else 0.0,
    }


def count_tuple(row):
    return tuple(int(row[k]) for k in COUNT_KEYS)


def write_csv(path, rows):
    require(bool(rows), f"No output rows for {path.name}")
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plan(args):
    # Lazy imports allow the pure exact optimizer to be tested independently.
    import compare_crack_focused_confidence as day31
    import visualize_crack_focused_confidence as day31_visuals

    args.day31_dir = args.day31_dir.resolve()
    require(args.day31_dir.is_dir(), f"Missing Day 31 full report folder: {args.day31_dir}")
    metadata = day31.read_json(args.day31_dir / "experiment_settings.json")
    require(metadata.get("day") == 31 and metadata.get("smoke_test") is False,
            "Day 32 requires the FULL Day 31 run, not its five-image smoke report")
    for attr in ("day25_dir", "day26_dir", "day30_dir"):
        value = getattr(args, attr)
        if value is None:
            value = Path(metadata[attr])
        setattr(args, attr, value.resolve())
    args.limit = None

    source_hashes = {name: day31.digest(args.day31_dir / name) for name in SOURCE_FILES}
    # Reuse the already-proven Day 31 chain of checkpoint, label, software,
    # manifest and historical result checks. This function does not infer.
    (files, hashes, provenance, _, _, full, loaded, val,
     old_report, protected) = day31.verify_inputs(args)
    protected.update({str(args.day31_dir / n): h for n, h in source_hashes.items()})
    require(len(files) == 810, "Unexpected validation dataset size")
    require(metadata["checkpoint_sha256"] == hashes
            and metadata["validation_manifest_sha256"] == provenance["validation_manifest_sha256"]
            and metadata["validation_label_sha256"] == provenance["validation_label_sha256"],
            "Day 31 report does not match current checkpoint/validation identities")
    # Day 31 visualization's load function checks all 14 CSV reports,
    # all historical count checks, the detailed GT records and their geometry.
    oi, ci, *_ = day31_visuals.load_reports(args.day31_dir, args.day26_dir)
    print("Day 31 full reports: 72 overall, 432 per-class and 52,320 detailed GT rows verified.")
    print("Day 31 historical reproducibility: 1,680/1,680 matched.")
    thresholds = tuple(day31.THRESHOLDS)
    names = tuple(day31.NAMES)
    count = len(names)
    require(count == 6 and len(thresholds) == 12, "Unexpected class/threshold grid")
    require(names[2].lower() == "crack", "Unexpected crack class ID")
    overall, per_class, effects, traces, threshold_vectors = [], [], [], [], []
    vectors = {}
    for model in day31.MODELS:
        for size in day31.RESOLUTIONS:
            case = dict(model=model, evaluation_resolution=size)
            groups = tuple(tuple(Option(
                t,
                int(ci[model, size, t, c]["ground_truth"]),
                int(ci[model, size, t, c]["true_positives"]),
                int(ci[model, size, t, c]["false_positives"]),
            ) for t in thresholds) for c in range(count))
            for idx, threshold in enumerate(thresholds):
                opts = tuple(g[idx] for g in groups)
                require(count_tuple(metrics(opts, day31.score, day31.WEAK)) ==
                        count_tuple(oi[model, size, threshold]),
                        f"Global policy counts do not reconcile: {model}/{size}/{threshold}")
            selected, trace = select_policies(groups, thresholds, day31.FIXED)
            traces.extend({**case, **r} for r in trace)
            vectors[model, size] = selected
            rows = {}
            for policy, opts in selected.items():
                identity = {**case, "policy": policy}
                op = metrics(opts, day31.score, day31.WEAK)
                class_metrics = [day31.score(o.tp, o.fp, o.gt - o.tp) for o in opts]
                require(all(sum(r[k] for r in class_metrics) == op[k] for k in COUNT_KEYS),
                        f"Invalid pooled policy counts: {identity}")
                crack = class_metrics[2]
                row = {**identity, **op,
                       "crack_true_positives": crack["true_positives"],
                       "crack_false_positives": crack["false_positives"],
                       "crack_false_negatives": crack["false_negatives"],
                       "crack_precision_percent": crack["precision_percent"],
                       "crack_recall_percent": crack["recall_percent"],
                       "crack_f1_percent": crack["f1_percent"]}
                rows[policy] = row
                overall.append(row)
                per_class.extend({
                    **identity, "class_id": c, "class": names[c],
                    "threshold": o.threshold, **class_metrics[c],
                } for c, o in enumerate(opts))
                threshold_vectors.append({**identity, "thresholds": {
                    names[c]: o.threshold for c, o in enumerate(opts)
                }})
            # The two global rows must reproduce their saved Day 31 results exactly.
            for p in ("fixed_025", "best_global_f1"):
                t = selected[p][0].threshold
                require(count_tuple(rows[p]) == count_tuple(oi[model, size, t]),
                        f"Global Day 31 count mismatch: {case}/{p}")
            # Compare like-for-like, against the best tested global threshold.
            baseline = rows["best_global_f1"]
            delta_fields = (
                "true_positives", "false_positives", "false_negatives",
                "precision_percent", "recall_percent", "f1_percent",
                "macro_f1_percent", "weak_class_recall_percent",
                "crack_true_positives", "crack_false_positives", "crack_false_negatives",
                "crack_precision_percent", "crack_recall_percent", "crack_f1_percent",
            )
            for p, r in rows.items():
                if p == "best_global_f1":
                    continue
                effects.append({**case, "baseline_policy": "best_global_f1", "policy": p,
                                **{"delta_" + k: round(r[k] - baseline[k], 4) for k in delta_fields}})
    require(len(overall) == 30 and len(per_class) == 180 and len(effects) == 24
            and len(threshold_vectors) == 30, "Incomplete Day 32 policy tables")
    # This uses no model predictions, so the unchanged inputs can be rechecked
    # before saving without an expensive second pass over inference.
    day31.comparison.verify_protected(protected)
    after = day31.comparison.day30.verify_labels(full, loaded, val, old_report)
    require(all(provenance[k] == v for k, v in after.items()),
            "Original/selected label hashes changed during planning")
    _, path_hash, label_hash = day31.previous.val_paths_and_hashes()
    require(path_hash == provenance["validation_manifest_sha256"]
            and label_hash == provenance["validation_label_sha256"],
            "Validation identity changed during planning")
    require(all(day31.digest(p) == hashes[m] for m, p in day31.CHECKPOINTS.items()),
            "A checkpoint changed during planning")

    report = {
        "day": 32, "stage": "policy_planning", "dataset_split": "validation",
        "table_derived": True, "new_inference_calls": 0, "test_evaluated": False,
        "independent_test_result": False, "training_performed": False,
        "protected_input_files_unchanged": True, "label_hashes_unchanged": True,
        "validated_source_day31": str(args.day31_dir),
        "day25_dir": str(args.day25_dir), "day26_dir": str(args.day26_dir),
        "day30_dir": str(args.day30_dir),
        "day31_source_sha256": source_hashes,
        "checkpoint_sha256": hashes,
        "validation_manifest_sha256": path_hash, "validation_label_sha256": label_hash,
        "models": list(day31.MODELS), "evaluation_resolutions": list(day31.RESOLUTIONS),
        "evaluated_images": 810, "evaluated_annotations": 1744,
        "class_names": list(names), "class_counts": dict(zip(names, day31.COUNTS)),
        "thresholds": thresholds, "inference_confidence": thresholds[0],
        "fixed_comparison_threshold": day31.FIXED,
        "match_iou": day31.previous.MATCH_IOU, "lower_iou": day31.previous.LOWER_IOU,
        "nms_iou": day31.previous.NMS_IOU, "max_det": day31.previous.MAX_DET,
        "policies": POLICY_DESCRIPTION, "policy_thresholds": threshold_vectors,
        "grid_combinations_per_model_resolution": len(thresholds) ** count,
        "exact_pool_optimizer_certificate": "maximum integer residual=0 per case",
        "ties": "Global/classwise F1 ties choose higher threshold; pooled fractional subproblem ties choose more TP then higher threshold.",
        "source_count_reproducibility": {"checks": 1680, "differences": 0},
        "rounding": "Percentages rounded to four decimals; exact ratios used in selection. Effects subtract displayed four-decimal values.",
        "note": ("All counts are composed from Day 31 per-class results, using class-separable "
                 "correct-match stage on the same retained low-confidence post-NMS predictions. "
                 "Cross-class error types can change and cannot be composed from per-class counts. "
                 "Mixed vectors need direct re-filtering and rematching to verify counts and "
                 "measure errors; these candidates were selected and assessed using the same "
                 "validation data and cannot establish independent generalization or deployment readiness. "
                 "No thresholds, labels or weights were changed in the running application."),
    }
    print(f"Policies: {len(POLICIES)} | model-resolution cases: 6 | per-class rows: {len(per_class)}")
    print(f"Exact pooled F1 grid: {len(thresholds) ** count:,} possible vectors per case (not brute-force enumerated).")
    print("All six exact pooled-F1 optimality certificates: zero integer residual.")
    print("\n===== TABLE-DERIVED VALIDATION POLICY COMPARISON =====")
    print("Model   Size   Policy                    Pooled F1   Macro F1   Crack F1    TP     FP     FN")
    for row in overall:
        print(f"{row['model']:7} {row['evaluation_resolution']:4}px "
              f"{row['policy']:23} {row['f1_percent']:10.2f}% "
              f"{row['macro_f1_percent']:9.2f}% {row['crack_f1_percent']:9.2f}% "
              f"{row['true_positives']:5} {row['false_positives']:6} {row['false_negatives']:6}")
    print("\n===== DAY 30 / 480PX CANDIDATE THRESHOLDS =====")
    for policy, opts in vectors["Day 30", 480].items():
        print(f"{policy:23} " + " | ".join(f"{name}: {o.threshold:.2f}" for name, o in zip(names, opts)))
    print("\nNo inference performed, no training performed, reserved TEST not evaluated.")
    if args.dry_run:
        print("Dry run completed successfully! No reports created.")
        return
    out = OUTPUT
    if out.exists():
        out = out.with_name(f"{out.name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    out.mkdir(parents=True, exist_ok=False)
    for filename, rows in (
        ("policy_comparison.csv", overall),
        ("per_class_policy_comparison.csv", per_class),
        ("policy_effect_vs_best_global.csv", effects),
        ("pooled_optimizer_trace.csv", traces),
    ):
        write_csv(out / filename, rows)
    with (out / "experiment_settings.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"Reports saved: {out}")
    print("Day 32 policy planning completed successfully. Mixed-policy direct verification is next.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Check sources and calculate candidates; write no reports.")
    parser.add_argument("--day31-dir", type=Path, default=DEFAULT_DAY31)
    parser.add_argument("--day25-dir", type=Path, help="Override the Day 25 path saved in Day 31 metadata.")
    parser.add_argument("--day26-dir", type=Path, help="Override the Day 26 path saved in Day 31 metadata.")
    parser.add_argument("--day30-dir", type=Path, help="Override the Day 30 path saved in Day 31 metadata.")
    args = parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 32 CLASS-SPECIFIC CONFIDENCE POLICY PLANNING =====")
    plan(args)


if __name__ == "__main__":
    main()
