"""AutoInspect AI - Day 30: controlled three-checkpoint comparison.

Evaluate fresh Day 20, Day 25 and Day 30 best checkpoints on the original
validation split at 320 and 480 pixels using identical Day 25 settings.
No new training, reserved test evaluation or checkpoint/label edits.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import train_class_aware_model as train
import compare_class_aware_training as prior
import train_crack_focused_model as day30

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "data/processed/training"
EVALUATION = ROOT / "data/processed/evaluation"
DATASET = ROOT / "data/datasets/yolo/data.yaml"
OUTPUT = EVALUATION / "day30_crack_focused_training"
DAY25 = EVALUATION / "day25_class_aware_training"
CLASSES = prior.CLASSES
RESOLUTIONS = prior.EVAL_RESOLUTIONS
SETTINGS = dict(prior.SETTINGS)
CHECKPOINTS = [*prior.CHECKPOINTS,
    dict(model="Day 30", profile=day30.RUN, training_resolution=480,
         training_fraction=1.0, training_epochs=6, scale_augmentation=0.1,
         subset="crack_focused", training_annotations=1340)]
MODELS = tuple(item["model"] for item in CHECKPOINTS)
require = train.require
digest = train.sha_file


def index_rows(rows, model, per_class=False):
    result = {}
    for row in rows:
        if row["model"] != model:
            continue
        key = (int(row["evaluation_resolution"]),)
        if per_class:
            c = int(row["class_id"])
            require(0 <= c < 6 and row["category"] == CLASSES[c],
                    f"{model} class identity differs")
            require(int(row["ground_truth"]) == prior.EXPECTED_COUNTS[c],
                    f"{model} ground truth differs")
            key += (c,)
        else:
            require(int(row["validation_images"]) == 810 and int(row["annotations"]) == 1744,
                    f"{model} validation totals differ")
        require(key not in result, f"Duplicate {model} metric row: {key}")
        for field in (prior.CLASS_KEYS if per_class else prior.OVERALL_KEYS):
            value = float(row[field])
            require(math.isfinite(value) and 0 <= value <= 100,
                    f"Invalid {model} {field}: {value}")
        result[key] = row
    expected = {(s, c) for s in RESOLUTIONS for c in range(6)} if per_class else {
        (s,) for s in RESOLUTIONS}
    require(set(result) == expected, f"Missing/extra {model} comparison rows")
    return result


def verify_day25_report(directory, old_report):
    history = prior.read_json(directory / "experiment_settings.json")
    for key, value in {
        "day": 25, "split": "val", "validation_images": 810, "annotations": 1744,
        "class_counts": dict(zip(CLASSES, prior.EXPECTED_COUNTS)),
        "settings": SETTINGS, "evaluation_resolutions": list(RESOLUTIONS),
        "validation_manifest_sha256": old_report["validation_manifest_sha256"],
        "validation_label_sha256": old_report["validation_label_sha256"],
        "selected_training_manifest_sha256": old_report["selected_manifest_sha256"],
        "ultralytics_version": old_report["ultralytics_version"],
        "pytorch_version": old_report["torch_version"],
    }.items():
        require(history.get(key) == value, f"Day 25 evaluation report differs: {key}")
    for item, field in zip(CHECKPOINTS[:2], ("baseline_best_sha256", "new_best_sha256")):
        saved = history.get("checkpoints", {}).get(item["model"], {})
        expected_path = TRAINING / item["profile"] / "weights/best.pt"
        require(saved.get("sha256") == old_report[field] == digest(expected_path),
                f"Historical {item['model']} evaluation checkpoint hash differs")
        require(train.resolve(saved.get("path"), ROOT) == expected_path.resolve(),
                "Historical checkpoint path differs")
    overall = prior.read_csv(directory / "checkpoint_class_aware_comparison.csv")
    classes = prior.read_csv(directory / "checkpoint_per_class_comparison.csv")
    require(len(overall) == 4 and len(classes) == 24,
            "Historical Day 25 comparison row counts differ")
    for model in MODELS[:2]:
        index_rows(overall, model)
        index_rows(classes, model, True)
    return index_rows(overall, "Day 25"), index_rows(classes, "Day 25", True)


def verify_inputs(directory):
    # Reuse existing Day 25 preflight to reconcile historical Day 20
    # and Day 25 weights, args, manifests, validation hashes and versions.
    _, old_report, val, hist20_overall, hist20_classes = prior.verify_inputs()
    history25 = verify_day25_report(directory, old_report)

    report_path = day30.TARGET / "day30_experiment_settings.json"
    report = prior.read_json(report_path)
    for key, value in {
        "day": 30, "completed_epochs": 6, "actual_trainer_dataset_check": True,
        "unexpected_saved_argument_differences": {},
        "protected_input_files_unchanged": True,
        "original_and_selected_label_hashes_unchanged": True,
        "training_images": 563, "training_class_counts": list(day30.TRAIN_COUNTS),
        "training_crack_geometry_counts": list(day30.FEATURE_COUNTS[6:]),
        "training_crack_images": 114, "validation_images": 810,
        "validation_class_counts": list(prior.EXPECTED_COUNTS),
        "selected_manifest_sha256": day30.DIGEST,
        "original_training_label_sha256": day30.day29.LABEL_DIGEST,
        "validation_manifest_sha256": old_report["validation_manifest_sha256"],
        "validation_label_sha256": old_report["validation_label_sha256"],
        "initial_weights_sha256": old_report["initial_weights_sha256"],
        "ultralytics_version": old_report["ultralytics_version"],
        "torch_version": old_report["torch_version"],
        "day20_best_sha256": old_report["baseline_best_sha256"],
        "day25_best_sha256": old_report["new_best_sha256"],
    }.items():
        require(report.get(key) == value, f"Day 30 training report differs: {key}")
    for key, path in (("baseline_run", day30.BASE), ("day25_run", day30.AWARE),
                      ("output_run", day30.TARGET)):
        require(train.resolve(report.get(key), ROOT) == path.resolve(),
                f"Day 30 report path differs: {key}")
    require(day30.fingerprint_protected_files() == report["protected_input_sha256"],
            "A Day 30 protected input changed after training")
    for name, key in (("best.pt", "new_best_sha256"), ("last.pt", "new_last_sha256")):
        require(digest(day30.TARGET / "weights" / name) == report[key],
                f"Day 30 checkpoint hash differs: {name}")
    day30.verify_epoch_log(day30.TARGET / "results.csv")
    args = train.mapping(day30.TARGET / "args.yaml")
    prev = train.mapping(day30.AWARE / "args.yaml")
    base = train.mapping(day30.BASE / "args.yaml")
    diffs25 = train.saved_argument_changes(prev, args, day30.AWARE)
    diffs20 = train.saved_argument_changes(base, args, day30.BASE)
    require(set(diffs25) == {"data", "name", "save_dir"}
            and diffs25 == report["day25_to_day30_argument_differences"],
            "Day 30 arguments no longer match Day 25 controlled plan")
    require(set(diffs20) == {"data", "fraction", "name", "save_dir"}
            and diffs20 == report["day20_to_day30_argument_differences"],
            "Day 30 arguments no longer match Day 20 controlled plan")
    require(train.resolve(args.get("data"), ROOT) == day30.DATA.resolve()
            and args.get("fraction") == 1.0 and args.get("name") == day30.RUN
            and train.resolve(args.get("save_dir"), ROOT) == day30.TARGET.resolve(),
            "Day 30 training data or output differs")

    root = DATASET.parent.resolve()
    train_root = (root / "images/train").resolve()
    full = train.get_paths(train_root, 1.0)
    require(len(full) == 2816 and all(p.is_relative_to(train_root) for p in full),
            "Original TRAIN image count/path differs")
    selected = train.read_lines(day30.RELATIVE)
    require(len(selected) == len(set(selected)) == 563
            and train.sha_names(selected) == day30.DIGEST,
            "Day 29 selected manifest differs")
    require(digest(day30.MANIFEST) == report["loader_file_sha256"],
            "Day 29 loader manifest SHA256 differs")
    paths = [(train_root / name).resolve() for name in selected]
    require(all(p.is_relative_to(train_root) for p in paths)
            and set(paths) <= set(full), "Selected paths outside original train")
    loaded = train.get_paths(day30.MANIFEST, 1.0)
    require(len(loaded) == 563 and set(loaded) == set(paths)
            and not set(loaded) & set(val), "Actual selected image paths differ")
    hashes = day30.verify_labels(full, loaded, val, old_report)
    require(all(report[k] == v for k, v in hashes.items()),
            "Original/selected/validation labels no longer match Day 30 report")

    histories = {"Day 20": (hist20_overall, hist20_classes), "Day 25": history25}
    # Snapshot all source files that must remain unchanged during evaluation.
    protected = day30.fingerprint_protected_files()
    extra = [report_path, day30.TARGET / "args.yaml", day30.TARGET / "results.csv",
             day30.TARGET / "weights/best.pt", day30.TARGET / "weights/last.pt",
             directory / "experiment_settings.json",
             directory / "checkpoint_class_aware_comparison.csv",
             directory / "checkpoint_per_class_comparison.csv",
             prior.HISTORICAL / "experiment_settings.json",
             prior.HISTORICAL / "checkpoint_augmentation_comparison.csv",
             prior.HISTORICAL / "checkpoint_per_class_comparison.csv"]
    protected.update({str(p): digest(p) for p in extra})
    print("Verified Day 30 six completed epochs, checkpoint hashes and original labels.")
    print("All three training runs match the controlled plan; only intended arguments differ.")
    print("Historical Day 20 and Day 25 evaluation reports: verified.")
    print("Original validation: 810 images / 1,744 annotations; reserved TEST not evaluated.")
    return report, val, full, loaded, old_report, histories, protected


def effect_rows(overall, classes):
    oi = {m: index_rows(overall, m) for m in MODELS}
    ci = {m: index_rows(classes, m, True) for m in MODELS}
    result = []
    for before, after in (("Day 20", "Day 25"), ("Day 20", "Day 30"), ("Day 25", "Day 30")):
        for size in RESOLUTIONS:
            def add(category, metric, a, b):
                result.append(dict(baseline_model=before, candidate_model=after,
                                   evaluation_resolution=size, category=category, metric=metric,
                                   baseline_percent=a, candidate_percent=b,
                                   change_percentage_points=round(b - a, 6)))
            for field in prior.OVERALL_KEYS:
                add("all", field, float(oi[before][(size,)][field]),
                    float(oi[after][(size,)][field]))
            for c, category in enumerate(CLASSES):
                field = "AP50_95_percent"
                add(category, field, float(ci[before][(size, c)][field]),
                    float(ci[after][(size, c)][field]))
    require(len(result) == 66, "Incomplete pairwise effect table")
    return result


def historical_checks(overall, classes, histories):
    checks = []
    for model, (old_o, old_c) in histories.items():
        for scope, new, old, fields in (
            ("overall", index_rows(overall, model), old_o, prior.OVERALL_KEYS),
            ("class", index_rows(classes, model, True), old_c, prior.CLASS_KEYS),
        ):
            for key in sorted(new):
                for metric in fields:
                    a, b = float(old[key][metric]), float(new[key][metric])
                    delta = b - a
                    checks.append(dict(model=model, scope=scope, evaluation_resolution=key[0],
                                       category=CLASSES[key[1]] if scope == "class" else "all",
                                       metric=metric, historical_percent=a, repeated_percent=b,
                                       difference_percentage_points=round(delta, 6),
                                       within_tolerance=abs(delta) <= prior.BASELINE_TOLERANCE_PP + 1e-9))
    require(len(checks) == 116, "Expected 58 historical checks per old model")
    return checks


def verify_protected(protected):
    for path, original_hash in protected.items():
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        require(p.is_file() and digest(p) == original_hash,
                f"Protected source changed during evaluation: {p}")


def evaluate(directory, checked):
    import torch
    import ultralytics
    from ultralytics import YOLO

    report, validation_paths, full, loaded, old_report, histories, protected = checked
    verify_protected(protected)
    run = OUTPUT
    if run.exists():
        run = run.with_name(run.name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True, exist_ok=False)
    checkpoints = {}
    for item in CHECKPOINTS:
        path = TRAINING / item["profile"] / "weights/best.pt"
        checkpoints[item["model"]] = dict(item, path=path.relative_to(ROOT).as_posix(),
                                           sha256=digest(path))
    all_overall, all_classes = [], []
    started = time.perf_counter()
    for item in CHECKPOINTS:
        weight = ROOT / checkpoints[item["model"]]["path"]
        for size in RESOLUTIONS:
            print(f"\nEvaluating {item['model']} ({item['subset']}) at {size}px...")
            model = YOLO(str(weight))
            require(prior.class_names(model.names) == CLASSES, "Checkpoint class mapping differs")
            verified = {"actual": False}

            def verify_loaded_validation(validator):
                ds = validator.dataloader.dataset
                actual = [Path(p).resolve() for p in ds.im_files]
                require(len(actual) == len(validation_paths)
                        and set(actual) == set(validation_paths),
                        "Actual validator image set differs")
                require(train.loaded_counts(ds) == prior.EXPECTED_COUNTS,
                        "Actual validator class counts differ")
                verified["actual"] = True

            model.add_callback("on_val_end", verify_loaded_validation)
            t0 = time.perf_counter()
            metrics = model.val(data=str(DATASET), imgsz=size,
                                project=str(run / "validation_runs"),
                                name=f"{item['profile']}_eval_{size}", **SETTINGS)
            require(verified["actual"], "Actual validation dataset callback did not run")
            row, rows = prior.extract_metrics(metrics, item, size, time.perf_counter() - t0)
            all_overall.append(row)
            all_classes.extend(rows)
            prior.write_csv(run / "checkpoint_crack_focused_comparison.csv", all_overall)
            prior.write_csv(run / "checkpoint_per_class_comparison.csv", all_classes)
            print(f"mAP50-95: {row['mAP50_95_percent']:.4f}% | "
                  f"Crack AP50-95: {rows[2]['AP50_95_percent']:.4f}% | "
                  f"Weak-class mean AP50-95: {row['weak_class_mean_AP50_95_percent']:.4f}%")
            del model, metrics

    require(len(all_overall) == 6 and len(all_classes) == 36, "Incomplete 3 x 2 evaluation")
    changes = effect_rows(all_overall, all_classes)
    history = historical_checks(all_overall, all_classes, histories)
    prior.write_csv(run / "crack_focused_training_effect.csv", changes)
    prior.write_csv(run / "historical_baseline_check.csv", history)
    matched = all(r["within_tolerance"] for r in history)
    max_delta = max(abs(r["difference_percentage_points"]) for r in history)
    best = max(all_overall, key=lambda r: r["mAP50_95_percent"])
    best_weak = max(all_overall, key=lambda r: r["weak_class_mean_AP50_95_percent"])
    best_crack = max((r for r in all_classes if r["class_id"] == 2),
                     key=lambda r: r["AP50_95_percent"])
    verify_protected(protected)
    require(all(digest(ROOT / item["path"]) == item["sha256"]
                for item in checkpoints.values()), "Checkpoint changed during evaluation")
    require(all(report[k] == v for k, v in
                day30.verify_labels(full, loaded, validation_paths, old_report).items()),
            "Original or selected label hashes changed during evaluation")
    metadata = dict(day=30, dataset=DATASET.relative_to(ROOT).as_posix(), split="val",
                    validation_images=810, annotations=1744,
                    class_counts=dict(zip(CLASSES, prior.EXPECTED_COUNTS)),
                    validation_manifest_sha256=report["validation_manifest_sha256"],
                    validation_label_sha256=report["validation_label_sha256"],
                    selected_training_manifest_sha256=report["selected_manifest_sha256"],
                    checkpoints=checkpoints, evaluation_resolutions=list(RESOLUTIONS),
                    settings=SETTINGS, ultralytics_version=ultralytics.__version__,
                    pytorch_version=str(torch.__version__),
                    day25_evaluation_report=str(directory),
                    elapsed_seconds=round(time.perf_counter() - started, 2),
                    training_argument_differences={
                        "day20_to_day30": report["day20_to_day30_argument_differences"],
                        "day25_to_day30": report["day25_to_day30_argument_differences"]},
                    protected_input_files_unchanged=True, label_hashes_unchanged=True,
                    historical_baseline_match=matched,
                    historical_baseline_tolerance_pp=prior.BASELINE_TOLERANCE_PP,
                    historical_baseline_max_absolute_difference_pp=max_delta,
                    historical_baseline_checks=len(history),
                    best_by_validation_mAP50_95=best,
                    best_by_weak_class_mean_AP50_95=best_weak,
                    best_by_crack_AP50_95=best_crack,
                    note=("Single training seed; equal image count but different images and raw "
                          "annotation counts. Validation comparison, not independent test or "
                          "statistical significance. AP and Ultralytics precision/recall are "
                          "not fixed-confidence pooled operating metrics. Inference timing "
                          "is CPU forward-pass timing, not end-to-end latency."))
    (run / "experiment_settings.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print("\n===== CONTROLLED THREE-CHECKPOINT COMPARISON =====")
    print(f"{'Model':<8} {'Eval':>5} {'P %':>8} {'R %':>8} {'mAP50 %':>9} {'mAP95 %':>9} "
          f"{'Crack AP %':>11} {'Weak AP %':>10}")
    for r in all_overall:
        crack = next(c["AP50_95_percent"] for c in all_classes if c["model"] == r["model"]
                     and c["evaluation_resolution"] == r["evaluation_resolution"] and c["class_id"] == 2)
        print(f"{r['model']:<8} {r['evaluation_resolution']:>5} {r['precision_percent']:>8.2f} "
              f"{r['recall_percent']:>8.2f} {r['mAP50_percent']:>9.2f} "
              f"{r['mAP50_95_percent']:>9.2f} {crack:>11.4f} "
              f"{r['weak_class_mean_AP50_95_percent']:>10.4f}")
    print("\n===== DAY 30 SAME-RESOLUTION CHANGES =====")
    for r in changes:
        if r["candidate_model"] == "Day 30" and (
            r["metric"] in ("mAP50_95_percent", "weak_class_mean_AP50_95_percent")
            or r["category"] == "crack"):
            print(f"{r['baseline_model']} -> Day 30 | {r['evaluation_resolution']}px | "
                  f"{r['category']} {r['metric']}: {r['change_percentage_points']:+.4f} pp")
    print(f"Historical reproducibility: {sum(r['within_tolerance'] for r in history)}/116 checks "
          f"within {prior.BASELINE_TOLERANCE_PP} pp (max delta {max_delta:.6f} pp).")
    if not matched:
        print("WARNING: historical metrics differ; investigate before interpreting gains.")
    print(f"Best overall mAP50-95: {best['model']} / {best['evaluation_resolution']}px: "
          f"{best['mAP50_95_percent']:.4f}%")
    print(f"Best crack AP50-95: {best_crack['model']} / {best_crack['evaluation_resolution']}px: "
          f"{best_crack['AP50_95_percent']:.4f}%")
    print(f"Reports saved: {run}")
    print("Day 30 controlled checkpoint comparison completed successfully. No labels or weights changed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Verify inputs only; no inference or report directory")
    parser.add_argument("--day25-dir", type=Path, default=DAY25,
                        help="Completed Day 25 comparison directory if suffixed")
    args = parser.parse_args()
    directory = args.day25_dir.resolve()
    print("===== AUTOINSPECT AI - DAY 30 CRACK-FOCUSED CHECKPOINT COMPARISON =====")
    checked = verify_inputs(directory)
    print("Three checkpoints x two resolutions = six validation runs.")
    print("Matched settings:", SETTINGS)
    if args.dry_run:
        print("Dry run completed successfully! No inference performed or reports created.")
        return
    evaluate(directory, checked)


if __name__ == "__main__":
    main()
