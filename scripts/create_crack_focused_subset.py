"""AutoInspect AI - Day 29: same-budget crack-focused training subset.

Uses only original TRAIN images and labels, starting from the verified Day 24
subset. Whole images are exchanged; no label edits, cropping, oversampling,
training, inference or validation/test image scanning. Dry run computes the
actual candidate without writing reports. Requires Day 23 audit and NumPy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
import audit_training_dataset as day23

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/processed/evaluation/day29_crack_focused_subset"
DAY24 = ROOT / "data/processed/evaluation/day24_class_aware_subset"
LABEL_DIGEST = "70f645b3979ee6a6157bf9fca9c4def65b9f4893a36232a6cbfca7859d65dae8"
DAY20_DIGEST = "0845a158acb7d68512aabacb2b51c4a6874ccfa8ae18a87ecd56342ef0b2a2db"
DAY24_DIGEST = "3966c5ec40d51d4111867e2a62b8056a89047462a15dad5f37249f500ae447f6"
DAY24_LOADER_DIGEST = "167503d383dcb5229548c195da2994913e376688be75f3e2f6a390f64f506828"
NAMES = day23.NAMES
STRATA = ("small_and_thin", "small_only", "thin_only", "neither")
FEATURES = NAMES + STRATA
FULL = (1806, 2560, 651, 475, 494, 225, 175, 84, 9, 383)
BASE = (336, 383, 109, 143, 120, 100, 30, 14, 3, 62)
AWARE = (361, 512, 130, 95, 99, 45, 35, 17, 2, 76)
BUDGET = 563
SEED = 29
PROPOSALS = 200_000
BATCH = 256
NONCRACK = np.array([0, 1, 3, 4, 5])
# Proposed counts, not measured results. Geometry targets sum to 228.
CRACK_TARGET = 228
GEOMETRY_TARGET = (70, 30, 3, 125)
LOW_FRACTION, HIGH_FRACTION = .18, .22
require = day23.require


def names_hash(names):
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lines(path):
    require(path.is_file(), f"Missing manifest: {path}")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    require(all(s and s == s.strip() for s in lines), f"Invalid manifest line: {path}")
    return lines


def loader_files(source):
    # Installed loader method only: no dataset initialization or caching.
    from ultralytics.data.base import BaseDataset
    stub = SimpleNamespace(fraction=1.0, prefix="Day 29 manifest: ")
    return [Path(p).resolve() for p in BaseDataset.get_img_files(stub, str(source))]


def stratum(w, h):
    small = w * h < 1024
    thin = min(w, h) < 16
    return 0 if small and thin else 1 if small else 2 if thin else 3


def verify_inputs():
    images, labels = day23.verify_config()
    paths, budget, version = day23.select_images(images)
    images, labels = images.resolve(), labels.resolve()
    names = [p.relative_to(images).as_posix() for p in paths]
    require(budget == BUDGET and len(names) == 2816, "Source image budget changed")
    require(names_hash(names[:BUDGET]) == DAY20_DIGEST, "Day 20 manifest changed")
    aware_names = read_lines(DAY24 / "selected_images_relative.txt")
    require(len(aware_names) == len(set(aware_names)) == BUDGET,
            "Wrong Day 24 manifest size or duplicates")
    require(names_hash(aware_names) == DAY24_DIGEST, "Day 24 relative manifest changed")
    mapping = {name: i for i, name in enumerate(names)}
    require(set(aware_names) <= mapping.keys(), "Day 24 includes non-training images")
    aware_indices = np.array([mapping[n] for n in aware_names], dtype=int)
    loader_path = DAY24 / "train_class_aware.txt"
    require(file_hash(loader_path) == DAY24_LOADER_DIGEST, "Day 24 loader manifest changed")
    loader_paths = [Path(s) for s in read_lines(loader_path)]
    require(all(p.is_absolute() for p in loader_paths), "Day 24 loader paths must be absolute")
    expected_aware_paths = [paths[i] for i in aware_indices]
    require([p.resolve() for p in loader_paths] == expected_aware_paths,
            "Day 24 loader file differs from relative manifest")
    require(sorted(loader_files(loader_path)) == sorted(expected_aware_paths),
            "Installed loader did not reproduce Day 24 image set")

    old_yaml = day23.read_yaml(day23.DATA)
    aware_yaml = day23.read_yaml(DAY24 / "data_class_aware.yaml")
    dataset = day23.DATA.parent.resolve()

    def resolve(value):
        require(isinstance(value, str) and bool(value.strip()), "Invalid dataset path")
        p = Path(value)
        return (p if p.is_absolute() else dataset / p).resolve()

    require(Path(aware_yaml["path"]).resolve() == dataset, "Day 24 dataset root differs")
    require(resolve(aware_yaml["train"]) == loader_path.resolve(),
            "Day 24 YAML does not use the verified list")
    require(resolve(aware_yaml["val"]) == resolve(old_yaml["val"]) ==
            (dataset / "images/val").resolve(), "Validation paths changed")
    require(resolve(aware_yaml["test"]) == (dataset / "images/test").resolve(),
            "Reserved test path differs")
    if old_yaml.get("test") is not None:
        require(resolve(old_yaml["test"]) == resolve(aware_yaml["test"]),
                "Original and Day 24 test paths differ")
    old_names = old_yaml.get("names")
    aware_class_names = aware_yaml.get("names")
    require(aware_yaml.get("nc") == 6 and
            (tuple(aware_class_names[i] for i in range(6)) if isinstance(aware_class_names, dict)
             else tuple(aware_class_names or ())) == tuple(NAMES), "Day 24 class mapping changed")
    print("Day 20 and Day 24 manifest identities and split paths: verified.")

    matrix = np.zeros((len(paths), len(FEATURES)), dtype=np.int64)
    image_meta = []
    label_digest = hashlib.sha256()
    used_labels = set()
    for i, (name, path) in enumerate(zip(names, paths)):
        label = (labels / Path(name).with_suffix(".txt")).resolve()
        require(label.is_relative_to(labels) and label not in used_labels,
                f"Unexpected label path: {label}")
        used_labels.add(label)
        rows = day23.read_labels(label)
        raw = label.read_bytes()
        label_digest.update(name.encode("utf-8") + b"\0" + hashlib.sha256(raw).digest())
        require(len({r[:5] for r in rows}) == len(rows), f"Duplicate label rows: {label}")
        width, height, orientation = day23.image_geometry(path)
        scale = min(480 / width, 480 / height)
        for c, x, y, w, h, outside in rows:
            matrix[i, c] += 1
            if c == 2:
                k = stratum(w * width * scale, h * height * scale)
                matrix[i, 6 + k] += 1
        image_meta.append((width, height, orientation))
        if (i + 1) % 500 == 0:
            print(f"Audited {i+1}/{len(paths)} original training images")
    require(label_digest.hexdigest() == LABEL_DIGEST, "Original training label digest changed")
    require({p.resolve() for p in labels.rglob("*.txt")} == used_labels, "Orphan training labels")
    require(tuple(matrix.sum(axis=0)) == FULL, "Full class or crack geometry counts changed")
    require(tuple(matrix[:BUDGET].sum(axis=0)) == BASE, "Day 20 class or geometry counts changed")
    require(tuple(matrix[aware_indices].sum(axis=0)) == AWARE, "Day 24 class or geometry counts changed")
    require(np.all(matrix[:, 2] == matrix[:, 6:].sum(axis=1)), "Crack strata do not reconcile")
    require(np.count_nonzero(matrix[:, 2]) == 434, "Crack-containing image count changed")
    require(np.count_nonzero(matrix[:BUDGET, 2]) == 75, "Day 20 crack image count changed")
    require(np.count_nonzero(matrix[aware_indices, 2]) == 86, "Day 24 crack image count changed")
    print(f"Original training label digest: {label_digest.hexdigest()}")
    print("Original training labels, class totals and 480px crack strata: verified.")

    cfg = dict(old_yaml)
    cfg["path"] = dataset.as_posix()
    cfg["train"] = (OUTPUT / "train_crack_focused.txt").resolve().as_posix()
    cfg["val"] = old_yaml["val"]
    cfg["test"] = old_yaml.get("test") or aware_yaml["test"]
    cfg["names"] = old_names
    return paths, names, aware_indices, matrix, image_meta, cfg, version


def optimization_spec(full, initial):
    target = full.astype(float) * BUDGET / 2816
    target[2] = CRACK_TARGET
    target[6:] = GEOMETRY_TARGET
    low = np.ceil(full[NONCRACK] * LOW_FRACTION).astype(int)
    high = np.floor(full[NONCRACK] * HIGH_FRACTION).astype(int)
    # Each geometry stratum must retain at least its Day 24 count.
    geo_floor = initial[6:].copy()
    weights = np.array([1, 1, 4, 1, 1, 1, 2, 1.5, .5, 1], dtype=float)
    return target, low, high, geo_floor, weights


def optimize(matrix, initial_indices, proposals=PROPOSALS, seed=SEED):
    full = matrix.sum(axis=0)
    current = matrix[initial_indices].sum(axis=0)
    target, low, high, geo_floor, weights = optimization_spec(full, current)
    def score(values):
        return np.sum(weights * ((values - target) / np.maximum(target, 1)) ** 2, axis=-1)

    require(np.all(current[NONCRACK] >= low) and np.all(current[NONCRACK] <= high),
            "Starting Day 24 subset violates noncrack coverage bounds")
    selected = np.zeros(len(matrix), dtype=bool)
    selected[initial_indices] = True
    require(selected.sum() == BUDGET, "Invalid starting subset")
    rng = np.random.default_rng(seed)
    best_score = float(score(current))
    trace = [dict(proposals_evaluated=0, accepted_swaps=0, objective=best_score,
                  crack_annotations=int(current[2]), small_or_thin_cracks=int(current[6:9].sum()))]
    accepted = total = feasible_proposals = 0
    while total < proposals:
        n = min(BATCH, proposals - total)
        out = rng.choice(np.flatnonzero(selected), size=n, replace=True)
        inc = rng.choice(np.flatnonzero(~selected), size=n, replace=True)
        candidates = current + matrix[inc] - matrix[out]
        feasible = (np.all(candidates[:, NONCRACK] >= low, axis=1) &
                    np.all(candidates[:, NONCRACK] <= high, axis=1) &
                    np.all(candidates[:, 6:] >= geo_floor, axis=1))
        feasible_proposals += int(feasible.sum())
        scores = np.where(feasible, score(candidates), np.inf)
        j = int(np.argmin(scores))
        total += n
        if scores[j] < best_score - 1e-12:
            selected[out[j]] = False
            selected[inc[j]] = True
            current = candidates[j]
            best_score = float(scores[j])
            accepted += 1
            trace.append(dict(proposals_evaluated=total, accepted_swaps=accepted,
                              objective=best_score, crack_annotations=int(current[2]),
                              small_or_thin_cracks=int(current[6:9].sum())))
    if trace[-1]["proposals_evaluated"] != total:
        trace.append(dict(proposals_evaluated=total, accepted_swaps=accepted,
                          objective=best_score, crack_annotations=int(current[2]),
                          small_or_thin_cracks=int(current[6:9].sum())))
    indices = np.flatnonzero(selected)
    require(len(indices) == BUDGET, "Candidate budget violation")
    require(np.array_equal(matrix[indices].sum(axis=0), current), "Optimization count mismatch")
    require(np.all(current[NONCRACK] >= low) and np.all(current[NONCRACK] <= high)
            and np.all(current[6:] >= geo_floor), "Final constraint violation")
    info = dict(seed=seed, proposals_evaluated=total, feasible_proposals=feasible_proposals,
                accepted_swaps=accepted, initial_objective=trace[0]["objective"],
                final_objective=best_score, target_counts=target.tolist(),
                noncrack_min_counts=low.tolist(), noncrack_max_counts=high.tolist(),
                minimum_crack_stratum_counts=geo_floor.tolist(), objective_weights=weights.tolist())
    return indices, trace, info


def pct(n, d):
    return round(100 * int(n) / int(d), 6) if d else 0.0


def reports(matrix, groups, names, meta):
    full = matrix.sum(axis=0)
    full_images_per_class = (matrix[:, :6] > 0).sum(axis=0)
    class_rows, geometry, summaries = [], [], []
    for group, idx in groups.items():
        subset = matrix[idx]
        counts = subset.sum(axis=0)
        image_counts = (subset[:, :6] > 0).sum(axis=0)
        summaries.append(dict(group=group, images=len(idx), annotations=int(counts[:6].sum()),
                              image_coverage_pct=pct(len(idx), len(matrix)),
                              annotation_coverage_pct=pct(counts[:6].sum(), full[:6].sum()),
                              crack_images=int(image_counts[2]),
                              crack_image_coverage_pct=pct(image_counts[2], full_images_per_class[2]),
                              crack_annotations=int(counts[2]),
                              crack_annotation_coverage_pct=pct(counts[2], full[2]),
                              small_or_thin_cracks=int(counts[6:9].sum()),
                              small_or_thin_coverage_pct=pct(counts[6:9].sum(), full[6:9].sum())))
        for c, category in enumerate(NAMES):
            class_rows.append(dict(group=group, class_id=c, **{"class": category},
                images_with_class=int(image_counts[c]), full_train_images_with_class=int(full_images_per_class[c]),
                class_image_coverage_pct=pct(image_counts[c], full_images_per_class[c]),
                annotations=int(counts[c]), full_train_annotations=int(full[c]),
                class_annotation_coverage_pct=pct(counts[c], full[c]),
                annotation_share_pct=pct(counts[c], counts[:6].sum())))
        for k, name in enumerate(STRATA):
            n = counts[6+k]
            geometry.append(dict(group=group, geometry_stratum=name, crack_annotations=int(n),
                full_train_stratum_annotations=int(full[6+k]), stratum_coverage_pct=pct(n, full[6+k]),
                within_crack_share_pct=pct(n, counts[2])))
    members = {g: set(idx.tolist()) for g, idx in groups.items() if g != "full_train"}
    image_rows = []
    for i, (name, (width, height, orientation)) in enumerate(zip(names, meta)):
        row = dict(image=name, width=width, height=height, exif_orientation=orientation,
                   **{g: int(i in member) for g, member in members.items()},
                   annotations=int(matrix[i, :6].sum()))
        row.update({feature: int(x) for feature, x in zip(FEATURES, matrix[i])})
        image_rows.append(row)
    overlaps = []
    for a, b in (("day20", "day24"), ("day20", "day29"), ("day24", "day29")):
        shared = len(members[a] & members[b])
        union = len(members[a] | members[b])
        overlaps.append(dict(group_a=a, group_b=b, shared_images=shared,
                             only_a=BUDGET-shared, only_b=BUDGET-shared,
                             union_images=union, jaccard_pct=pct(shared, union)))
    return summaries, class_rows, geometry, image_rows, overlaps


def write_outputs(paths, names, cfg, indices, summaries, classes, geometry, images, overlaps, trace, settings):
    require(not OUTPUT.exists(), f"Output already exists: {OUTPUT}; preserve previous result")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".day29_", dir=OUTPUT.parent))
    try:
        relative = [names[i] for i in indices]
        selected_paths = [paths[i] for i in indices]
        (stage / "selected_images_relative.txt").write_text("\n".join(relative)+"\n", encoding="utf-8", newline="\n")
        manifest = stage / "train_crack_focused.txt"
        manifest.write_text("\n".join(p.as_posix() for p in selected_paths)+"\n",
                            encoding="utf-8", newline="\n")
        loaded = loader_files(manifest)
        require(len(loaded) == len(set(loaded)) == BUDGET and sorted(loaded) == sorted(selected_paths),
                "Installed loader did not reproduce Day 29 selection")
        settings.update(selected_manifest_sha256=names_hash(relative),
                        selected_loader_file_sha256=file_hash(manifest),
                        loader_manifest_verified=True)
        (stage / "data_crack_focused.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        for name, rows in (("subset_summary.csv", summaries), ("class_coverage.csv", classes),
                           ("crack_geometry_coverage.csv", geometry), ("image_selection.csv", images),
                           ("subset_overlap.csv", overlaps), ("optimization_trace.csv", trace)):
            day23.write_csv(stage / name, rows)
        (stage / "experiment_settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
        require(not OUTPUT.exists(), "Output appeared unexpectedly; refusing overwrite")
        stage.rename(OUTPUT)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Compute and verify candidate without saving")
    args = parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 29 CRACK-FOCUSED SUBSET =====")
    if not args.dry_run:
        require(not OUTPUT.exists(), f"Output already exists: {OUTPUT}")
    paths, names, aware, matrix, meta, cfg, version = verify_inputs()
    print(f"Optimization: {BUDGET} unique images | seed {SEED} | {PROPOSALS:,} swap proposals")
    candidate, trace, opt = optimize(matrix, aware)
    groups = dict(full_train=np.arange(len(paths)), day20=np.arange(BUDGET),
                  day24=aware, day29=candidate)
    summaries, classes, geometry, image_rows, overlaps = reports(matrix, groups, names, meta)
    counts = matrix[candidate].sum(axis=0)
    target_met = bool(counts[2] >= CRACK_TARGET)
    print(f"Accepted swaps: {opt['accepted_swaps']} | objective: "
          f"{opt['initial_objective']:.6f} -> {opt['final_objective']:.6f}")
    print("\nClass annotation coverage (original training denominators):")
    print(f"{'Class':<17} {'Day 20':>13} {'Day 24':>13} {'Day 29':>13}")
    for c, name in enumerate(NAMES):
        col = [f"{n:4d} ({100*n/FULL[c]:5.1f}%)" for n in (BASE[c], AWARE[c], counts[c])]
        print(f"{name:<17} {col[0]:>13} {col[1]:>13} {col[2]:>13}")
    print("\nCrack geometry at nominal 480px:")
    for k, name in enumerate(STRATA):
        n = int(counts[6+k])
        print(f"  {name:<17} {n:3d}/{FULL[6+k]:3d} ({100*n/FULL[6+k]:5.1f}%) "
              f"| proposed {GEOMETRY_TARGET[k]}")
    print(f"Crack target: {CRACK_TARGET}/651 | achieved: {int(counts[2])}/651 | "
          f"{'met' if target_met else 'not met'}")
    print(f"Day 29 crack-containing images: {summaries[-1]['crack_images']}")
    print(f"Small or thin cracks: {int(counts[6:9].sum())}/268 "
          f"({pct(counts[6:9].sum(),268):.2f}%)")
    print("Other-class coverage constraints and original Day 24 crack-stratum floors: satisfied.")
    print(f"Candidate manifest SHA256: {names_hash([names[i] for i in candidate])}")
    settings = dict(day=29, split="train", full_images=len(paths), selected_images=BUDGET,
                    full_annotations=sum(FULL[:6]), selected_annotations=int(counts[:6].sum()),
                    source_training_label_digest_sha256=LABEL_DIGEST,
                    day20_manifest_sha256=DAY20_DIGEST, day24_manifest_sha256=DAY24_DIGEST,
                    day24_loader_file_sha256=DAY24_LOADER_DIGEST,
                    ultralytics_version=version, numpy_version=np.__version__,
                    feature_order=list(FEATURES), noncrack_class_ids=NONCRACK.tolist(),
                    noncrack_coverage_bounds=[LOW_FRACTION,HIGH_FRACTION],
                    projected_size=480, small_area_threshold=1024, thin_side_threshold=16,
                    crack_target=CRACK_TARGET, crack_target_met=target_met,
                    geometry_targets=dict(zip(STRATA, GEOMETRY_TARGET)),
                    achieved_counts=counts.tolist(), recommended_training_fraction=1.0,
                    training_labels_modified=False, review_decisions_used_for_selection=False,
                    validation_test_images_scanned=False, training_or_inference_performed=False,
                    source_image_bytes_not_fingerprinted_on_day27=True,
                    optimizer="seeded batched feasible one-for-one swaps; strictly decreasing weighted squared relative count error; heuristic, not global optimum",
                    **opt)
    if args.dry_run:
        print("Dry run completed successfully. No reports created; no labels changed.")
        if not target_met:
            print("Target not met by this heuristic. Review results before generating the subset.")
        return
    write_outputs(paths, names, cfg, candidate, summaries, classes, geometry, image_rows, overlaps, trace, settings)
    print(f"Reports saved: {OUTPUT}")
    print("Day 29 subset preparation complete. No labels changed; no training performed.")
    if not target_met:
        print("Crack target not met. Treat this output as a candidate, not an achieved target.")


if __name__ == "__main__":
    main()
