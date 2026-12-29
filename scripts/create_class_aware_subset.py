"""AutoInspect AI - Day 24: create an explicit, class-aware training manifest.

Uses Day 23's verified training-only audit. Fixed budget: 563 unique images.
Optimizes representation toward the actual image fraction, not equal class
counts. No training, inference, copies of dataset images, or val/test scan.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

# Existing Day 23 code, in the same scripts/ folder.
import audit_training_dataset as audit23
from visualize_training_dataset_audit import validate as validate_day23

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "data/processed/evaluation/day23_training_dataset_audit"
OUTPUT = ROOT / "data/processed/evaluation/day24_class_aware_subset"
NAMES = audit23.NAMES
N_IMAGES, N_ROWS, BUDGET, SEED = 2816, 6211, 563, 42
FRACTION = BUDGET / N_IMAGES
TRIALS = 100_000
FULL = (1806, 2560, 651, 475, 494, 225)
PILOT = (336, 383, 109, 143, 120, 100)
GROUPS = ("day20_sorted", "seeded_random", "day24_class_aware")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha_names(names):
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def percent(n, d):
    return 100.0 * n / d if d else None


def pct_text(n, d):
    return f"{percent(n, d):.2f}%" if d else "N/A"


def csv_equal(saved, fresh):
    # Same Day 23 code and schema; compare all recorded columns/rows.
    return saved == [{k: "" if v is None else str(v) for k, v in r.items()} for r in fresh]


def build_features(manifest, annotations):
    """Six label counts, six image-presence flags, weak small/thin counts.

    Small and thin bins overlap; they are never added as object totals.
    Include empty-image presence if the original split contains any.
    """
    counts = np.asarray([[int(r[n]) for n in NAMES] for r in manifest], dtype=np.int64)
    require(counts.shape == (N_IMAGES, 6), "Unexpected manifest shape")
    require(tuple(counts.sum(axis=0)) == FULL and tuple(counts[:BUDGET].sum(axis=0)) == PILOT,
            "Day 23 class counts differ from the recorded experiment")
    require(np.all(counts >= 0) and int(counts.sum()) == N_ROWS, "Invalid annotation totals")
    idx = {r["image"]: i for i, r in enumerate(manifest)}
    small = np.zeros_like(counts)
    thin = np.zeros_like(counts)
    for a in annotations:
        i, c = idx[a["image"]], int(a["class_id"])
        small[i, c] += int(a["small"])
        thin[i, c] += int(a["thin"])
        require(a["duplicate_label_row"] == "0" and a["out_of_bounds_box"] == "0",
                "Unexpected Day 23 label-quality flags")
    # Objective feature weighting: annotation coverage takes precedence over
    # image-presence and geometry coverage, with slightly higher weak-class weights.
    features = np.column_stack((counts, counts > 0, small[:, :3], thin[:, :3],
                                counts.sum(axis=1) == 0)).astype(np.int64)
    labels = ([f"annotations:{n}" for n in NAMES] + [f"images_with_class:{n}" for n in NAMES]
              + [f"small:{n}" for n in NAMES[:3]] + [f"thin:{n}" for n in NAMES[:3]]
              + ["empty_label_images"])
    weights = np.asarray([5, 5, 5, 4, 4, 4] + [2]*6 + [1]*6 + [1], dtype=float)
    require(np.all(features[:, :18].sum(axis=0) > 0), "A class/weak geometry bin is absent")
    return counts, small, thin, features, labels, weights


def optimize(features, weights):
    """Seeded random starting subset followed by improving one-for-one swaps.

    Fixed seed, fixed proposal budget, no resampling/duplicates. Score is
    weighted squared relative error from each feature's proportional target.
    This is a heuristic, not a global-optimum guarantee.
    """
    rng = random.Random(SEED)
    start = sorted(rng.sample(range(N_IMAGES), BUDGET))
    selected = list(start)
    chosen = set(selected)
    remaining = [i for i in range(N_IMAGES) if i not in chosen]
    total = features.sum(axis=0)
    target = total * FRACTION
    # Features with zero population (e.g. empty images) contribute nothing.
    active = total > 0
    coeff = np.zeros(len(total), dtype=float)
    coeff[active] = weights[active] / target[active] ** 2

    def score(sums):
        return float(np.dot(coeff, (sums - target) ** 2))

    current = features[selected].sum(axis=0)
    value = score(current)
    start_score = value
    accepted = 0
    for _ in range(TRIALS):
        a, b = rng.randrange(BUDGET), rng.randrange(len(remaining))
        old, new = selected[a], remaining[b]
        trial = current + features[new] - features[old]
        cost = score(trial)
        if cost < value - 1e-14:
            selected[a], remaining[b] = new, old
            current, value = trial, cost
            accepted += 1
    selected = sorted(selected)
    require(len(selected) == len(set(selected)) == BUDGET, "Duplicate or incorrect selection size")
    require(np.array_equal(features[selected].sum(axis=0), current), "Optimizer count drift")
    require(value <= start_score, "Optimization worsened objective")
    return start, selected, score(features[:BUDGET].sum(axis=0)), start_score, value, accepted, target


def make_reports(manifest, counts, small, thin, features, feature_names, weights,
                 selections, scores, target):
    full = counts.sum(axis=0)
    full_presence = (counts > 0).sum(axis=0)
    summaries, classes, geometry, objective, image_rows = [], [], [], [], []
    old = set(selections[GROUPS[0]])
    random_set = set(selections[GROUPS[1]])
    new = set(selections[GROUPS[2]])
    for group in GROUPS:
        ix = selections[group]
        tot = counts[ix].sum(axis=0)
        present = (counts[ix] > 0).sum(axis=0)
        sums = features[ix].sum(axis=0)
        total_ann = int(tot.sum())
        weak, other = int(tot[:3].sum()), int(tot[3:].sum())
        require(len(ix) == len(set(ix)) == BUDGET and np.all(tot > 0), f"Invalid subset: {group}")
        summaries.append({
            "subset": group, "images": len(ix), "annotations": total_ann,
            "image_coverage_pct": 100 * FRACTION,
            "annotation_coverage_pct": percent(total_ann, N_ROWS),
            "weak_annotations": weak, "weak_coverage_pct": percent(weak, int(full[:3].sum())),
            "other_annotations": other, "other_coverage_pct": percent(other, int(full[3:].sum())),
            "empty_label_images": int((counts[ix].sum(axis=1) == 0).sum()),
            "overlap_with_day20": len(old.intersection(ix)),
            "objective_score": scores[group],
        })
        for c, name in enumerate(NAMES):
            n, d = int(tot[c]), int(full[c])
            classes.append({
                "subset": group, "class_id": c, "class": name, "annotations": n,
                "full_train_annotations": d, "annotation_coverage_pct": percent(n, d),
                "target_annotation_count": d * FRACTION,
                "annotation_delta_from_day20": n - PILOT[c],
                "annotation_coverage_delta_pp": percent(n, d) - percent(PILOT[c], d),
                "images_with_class": int(present[c]), "full_images_with_class": int(full_presence[c]),
                "class_image_coverage_pct": percent(int(present[c]), int(full_presence[c])),
            })
            for kind, arr, flag_bin, other_bin in (
                ("area", small, "area < 1024", "area >= 1024"),
                ("short_side", thin, "short side < 16", "short side >= 16"),
            ):
                for label, a in ((flag_bin, arr), (other_bin, counts-arr)):
                    bin_n, bin_d = int(a[ix, c].sum()), int(a[:, c].sum())
                    geometry.append({"subset": group, "class_id": c, "class": name,
                                     "geometry": kind, "bin": label, "annotations": bin_n,
                                     "full_train_bin_annotations": bin_d,
                                     "coverage_pct": percent(bin_n, bin_d)})
        for j, name in enumerate(feature_names):
            objective.append({"subset": group, "feature": name, "count": int(sums[j]),
                              "full_count": int(features[:, j].sum()), "target": float(target[j]),
                              "weight": float(weights[j]), "coverage_pct": percent(int(sums[j]), int(features[:, j].sum()))})
    for i, r in enumerate(manifest):
        image_rows.append({"order": i+1, "image": r["image"], "label": r["label"],
                           "day20_sorted": int(i in old), "seeded_random": int(i in random_set),
                           "day24_class_aware": int(i in new), **{n: int(counts[i,c]) for c,n in enumerate(NAMES)}})
    return summaries, classes, geometry, objective, image_rows


def verify_loader_manifest(path, expected):
    # Test the installed loader with fraction=1.0 and the real text list.
    from ultralytics.data.base import BaseDataset
    stub = SimpleNamespace(fraction=1.0, prefix="Day 24 manifest: ")
    received = [Path(p).resolve() for p in BaseDataset.get_img_files(stub, str(path))]
    require(len(received) == BUDGET and len(set(received)) == BUDGET
            and set(received) == set(expected), "Installed loader returned an unexpected manifest")
    require(received == sorted(received, key=lambda p: str(p)), "Loader did not sort manifest paths")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Check Day 23 reports and preview selection; no files written")
    args = parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 24 CLASS-AWARE SUBSET =====")
    if not args.dry_run:
        require(not OUTPUT.exists(), f"Output already exists: {OUTPUT}. Preserve or rename it before rerunning.")
    images, labels = audit23.verify_config()
    paths, budget, version = audit23.select_images(images)
    require(budget == BUDGET, "Training budget changed")
    meta, _, _, _, manifest = validate_day23(REPORT)
    annotations = read_csv(REPORT / "annotation_geometry.csv")
    require(meta["ultralytics_version"] == version, "Ultralytics version changed; repeat the audit before proceeding")
    require([p.relative_to(images.resolve()).as_posix() for p in paths] == [r["image"] for r in manifest],
            "Current training paths differ from Day 23 audit")
    for r in manifest:
        lab = (labels / r["label"]).resolve()
        require(lab.is_relative_to(labels.resolve()) and lab.is_file(), f"Missing/unsafe train label: {lab}")
    if not args.dry_run:
        print("Rechecking original training headers and labels against Day 23 reports...")
        actual_m, actual_g, orphan = audit23.audit(images, labels, paths, BUDGET)
        require(not orphan and csv_equal(manifest, actual_m) and csv_equal(annotations, actual_g),
                "Current training annotation counts/geometry/header records differ from Day 23. Stop and investigate.")
        print("Training metadata and geometry recheck: match")
    counts, small, thin, features, names, weights = build_features(manifest, annotations)
    print(f"Ultralytics: {version} | Seed: {SEED} | Image budget: {BUDGET}/{N_IMAGES} ({100*FRACTION:.4f}%)")
    print(f"Optimization: proportional coverage of all classes; {TRIALS:,} seeded swap proposals")
    random_ix, new_ix, old_score, random_score, new_score, accepted, target = optimize(features, weights)
    groups = dict(zip(GROUPS, [list(range(BUDGET)), random_ix, new_ix]))
    scores = dict(zip(GROUPS, [old_score, random_score, new_score]))
    summaries, classes, geometry, objective, image_rows = make_reports(
        manifest, counts, small, thin, features, names, weights, groups, scores, target)
    new_counts = counts[new_ix].sum(axis=0)
    require(new_score < old_score, "Class-aware score did not improve over sorted selection")
    require(np.all(new_counts[:3] > np.asarray(PILOT[:3])), "Not all weak classes increased; review selection before training")
    print("\n===== SAME-BUDGET CLASS ANNOTATION COVERAGE =====")
    print(f"{'Class':<15} {'Full':>6} {'Day 20':>15} {'Random':>15} {'Day 24':>15}")
    for c,n in enumerate(NAMES):
        v = [int(counts[groups[g],c].sum()) for g in GROUPS]
        display = [f"{x} ({pct_text(x,FULL[c])})" for x in v]
        print(f"{n:<15} {FULL[c]:>6} {display[0]:>15} {display[1]:>15} {display[2]:>15}")
    print("\n===== SUBSET SUMMARY =====")
    for r in summaries:
        print(f"{r['subset']:<18} | {r['images']} images | {r['annotations']} annotations | "
              f"Weak coverage {r['weak_coverage_pct']:.2f}% | Other {r['other_coverage_pct']:.2f}% | "
              f"Score {r['objective_score']:.6f}")
    print(f"Accepted swaps: {accepted} | Day 20 overlap: {len(set(new_ix).intersection(range(BUDGET)))}")
    print("\n===== WEAK-CLASS GEOMETRY (DAY 20 -> DAY 24) =====")
    for c,n in enumerate(NAMES[:3]):
        for label,arr in (("small",small),("thin",thin)):
            full_count = int(arr[:,c].sum())
            before,after = int(arr[:BUDGET,c].sum()),int(arr[new_ix,c].sum())
            print(f"{n:<8} | {label:<5} | {before}/{full_count} -> {after}/{full_count} "
                  f"({pct_text(before, full_count)} -> {pct_text(after, full_count)})")
    selected_names = [manifest[i]["image"] for i in new_ix]
    digest = sha_names(selected_names)
    print(f"Relative selected manifest SHA256: {digest}")
    if args.dry_run:
        print("Dry run completed successfully! No files created, no training or inference.")
        return

    # Create the output atomically, leaving original datasets and earlier runs intact.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".day24_", dir=OUTPUT.parent))
    try:
        selected_paths = [paths[i] for i in new_ix]
        manifest_path = stage / "train_class_aware.txt"
        # Absolute paths are written by the user's PC, not this script's authoring machine.
        manifest_path.write_text("\n".join(p.as_posix() for p in selected_paths)+"\n", encoding="utf-8")
        verify_loader_manifest(manifest_path, selected_paths)
        cfg = audit23.read_yaml(audit23.DATA)
        cfg["train"] = (OUTPUT / manifest_path.name).as_posix()
        cfg["path"] = audit23.DATA.parent.resolve().as_posix()
        # Preserve the original validation entry and any original test entry.
        with (stage / "data_class_aware.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        for filename, rows in (
            ("subset_summary.csv", summaries), ("class_coverage.csv", classes),
            ("geometry_coverage.csv", geometry), ("objective_features.csv", objective),
            ("image_selection.csv", image_rows)):
            audit23.write_csv(stage / filename, rows)
        # Store a portable selected-name list separately from the machine-local loader list.
        (stage / "selected_images_relative.txt").write_text("\n".join(selected_names)+"\n", encoding="utf-8")
        settings = {
            "project": "AutoInspect AI", "day":24, "dataset_split":"train",
            "full_images": N_IMAGES, "full_annotation_rows": N_ROWS, "selected_images": BUDGET,
            "seed": SEED, "swap_proposals": TRIALS, "accepted_swaps": accepted,
            "target_fraction": FRACTION, "objective": "weighted squared relative deviation from proportional feature targets",
            "feature_weights": dict(zip(names, map(float, weights))),
            "ultralytics_version": version, "score_by_subset": scores,
            "day23_pilot_manifest_sha256": meta["selected_manifest_sha256"],
            "selected_manifest_sha256": digest,
            "random_manifest_sha256": sha_names([manifest[i]["image"] for i in random_ix]),
            "selected_loader_file_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "recommended_training_fraction": 1.0, "loader_manifest_verified": True,
            "no_training": True, "no_inference": True, "validation_or_test_scanned": False,
            "limitations": [
                "Heuristic optimization, not proof of a globally optimal subset.",
                "Targets are proportional to the original training split, not equal number of annotations for each class.",
                "Geometry features are nominal 480px box estimates; small and thin bins overlap.",
                "Current Day 23 audit metadata and geometry are rechecked, not full image byte hashes or semantic labels.",
                "Matching coverage does not guarantee performance improvement.",
                "The loader list is machine-local; regenerate it after moving the dataset.",
                "Using a different image sample can change total annotations and content even at the same image budget."
            ]
        }
        (stage / "experiment_settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
        require(not OUTPUT.exists(), f"Output appeared during generation: {OUTPUT}")
        stage.rename(OUTPUT)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print("Installed loader manifest check: exactly 563 unique training images")
    print(f"Reports saved to: {OUTPUT}")
    print("Day 24 class-aware subset creation completed successfully!")


if __name__ == "__main__":
    main()
