"""AutoInspect AI Day 28: analyze the completed AI-assisted crack review.

Run from the existing project with the Day 23/27 audit scripts and Day 28
prepare_crack_review_verification.py. Rebuild the original review selection
and recheck training labels and subset manifests before analyzing exports.

No training, inference, evaluation on validation/test splits, or label edits.
The selected cases are enriched for previously flagged annotations.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import prepare_crack_review_verification as prepare

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "data/processed/evaluation/day28_crack_review_verification"
OUTPUT = PACKET / "analysis"
DECISIONS = prepare.DECISIONS
STRATA = prepare.STRATA
GROUPS = ("priority", "comparison")
# Explicit harmonization: Day 27 has more categories than Day 28.
PRIOR_MAP = {
    "correct": "accept",
    "ambiguous_class": "class_needs_review",
    "wrong_class": "class_needs_review",
    "loose_box": "box_needs_review",
    "incomplete_box": "box_needs_review",
    "unclear_damage": "unclear",
    "uncertain": "unclear",
    "other": "unclear",
}
ACTIONS = {
    "box_needs_review": "Expert check of box extent; propose coordinates only after confirmation.",
    "class_needs_review": "Expert check against crack-class rubric; do not relabel automatically.",
    "both_need_review": "Expert check of both class and box; resolve class before proposing coordinates.",
    "unclear": "Inspect original-resolution evidence; retain existing label pending expert judgment.",
}
LIMITATION = (
    "AI-assisted follow-up to an AI-assisted provisional review. Same source "
    "annotations; not independent human/expert ground truth. Targeted sample "
    "(14 priority, 6 comparison); no dataset-wide annotation error rate, "
    "model accuracy, or causal claim. Original image bytes were not fingerprinted "
    "on Day 27. Recommendations are advisory; no label changes."
)


def pct(n, d):
    return round(100.0 * n / d, 4) if d else None


def validate_export(packet, manifest, settings):
    """Compare the exports to the freshly rebuilt, source-verified packet."""
    stored = json.loads((packet / "review_settings.json").read_text(encoding="utf-8-sig"))
    prepare.require(stored == settings, "Review settings differ from source-verified packet.")
    stored_manifest = prepare.read_csv(packet / "review_manifest.csv")
    expected = [{f: str(m[f]) for f in prepare.FIELDS} for m in manifest]
    prepare.require(stored_manifest == expected, "Review manifest differs from source-verified selection.")
    path = packet / "review_decisions.json"
    before = prepare.digest(path)
    raw = prepare.verify_decisions(path, manifest, settings)
    prepare.require(prepare.digest(path) == before, "Decision file changed during validation.")
    prepare.require(len(raw) == 20 and len({r["image"] for r in raw}) == 20,
                    "Expected 20 distinct annotations in 20 images.")
    prepare.require(Counter(r["group"] for r in raw) == {"priority": 14, "comparison": 6},
                    "Review group sizes changed.")
    result = []
    for r in raw:
        row = dict(r)
        # The older helper uses a legacy human_decision field; do not imply independence.
        row["day28_decision"] = row.pop("human_decision")
        row["day27_harmonized"] = PRIOR_MAP[row["day27_status"]]
        row["day27_disposition"] = "accept" if row["day27_harmonized"] == "accept" else "review"
        row["day28_disposition"] = "accept" if row["day28_decision"] == "accept" else "review"
        row["binary_agreement"] = int(row["day27_disposition"] == row["day28_disposition"])
        row["harmonized_agreement"] = int(row["day27_harmonized"] == row["day28_decision"])
        row["recommended_action"] = ACTIONS.get(
            row["day28_decision"], "Keep existing label; no correction proposed.")
        result.append(row)
    return result, before


def counts(rows):
    c = Counter(r["day28_decision"] for r in rows)
    return {d: c[d] for d in DECISIONS}


def metrics(rows):
    c = counts(rows)
    n = len(rows)
    a = c["accept"]
    binary = sum(r["binary_agreement"] for r in rows)
    detailed = sum(r["harmonized_agreement"] for r in rows)
    return dict(
        reviewed=n, accepted=a, accepted_pct=pct(a, n),
        needs_review=n-a, needs_review_pct=pct(n-a, n),
        binary_agreement=binary, binary_agreement_pct=pct(binary, n),
        harmonized_agreement=detailed, harmonized_agreement_pct=pct(detailed, n),
        **{d: c[d] for d in DECISIONS},
    )


def build_analysis(rows, settings, file_hash):
    n = len(rows)
    detail = metrics(rows)
    groups = {g: metrics([r for r in rows if r["group"] == g]) for g in GROUPS}
    strata = {s: metrics([r for r in rows if r["geometry_stratum"] == s]) for s in STRATA}
    transitions = Counter((r["day27_harmonized"], r["day28_decision"]) for r in rows)
    binary_transitions = Counter((r["day27_disposition"], r["day28_disposition"]) for r in rows)
    disagreements = [r["task_id"] for r in rows if not r["harmonized_agreement"]]
    binary_changes = [r["task_id"] for r in rows if not r["binary_agreement"]]
    prepare.require(sum(transitions.values()) == n and sum(binary_transitions.values()) == n,
                    "Transition counts do not reconcile.")
    prepare.require(len(disagreements) == n-detail["harmonized_agreement"]
                    and len(binary_changes) == n-detail["binary_agreement"],
                    "Agreement counts do not reconcile.")
    return dict(
        day=28, split="train", packet_id=settings["packet_id"],
        reviewer=rows[0]["reviewer"], review_method="AI-assisted follow-up",
        decision_file_sha256=file_hash,
        source_review_csv_sha256=settings["source_review_csv_sha256"],
        source_training_label_digest_sha256=settings["source_training_label_digest_sha256"],
        reviewed_annotations=n, reviewed_images=len({r["image"] for r in rows}),
        source_integrity="Verified by Day 28 preparation against Day 27 reports, training labels and source subset manifests.",
        source_image_bytes_not_fingerprinted_on_day27=True,
        independent_expert_ground_truth=False, original_labels_modified_by_script=False,
        decision_counts=counts(rows), overall=detail, by_group=groups, by_geometry=strata,
        day27_harmonization=PRIOR_MAP,
        binary_transitions={a: {b: binary_transitions[a, b] for b in ("accept", "review")}
                            for a in ("accept", "review")},
        harmonized_transitions={a: {b: transitions[a, b] for b in DECISIONS} for a in DECISIONS},
        changed_harmonized_decision_ids=disagreements,
        changed_binary_disposition_ids=binary_changes,
        class_check_candidates=detail["class_needs_review"]+detail["both_need_review"],
        box_check_candidates=detail["box_needs_review"]+detail["both_need_review"],
        unclear_candidates=detail["unclear"],
        limitations=LIMITATION,
    )


def build_markdown(summary, rows):
    a = summary["overall"]
    lines = [
        "# AutoInspect AI - Day 28 crack annotation verification",
        "",
        "**Method:** AI-assisted follow-up on 20 selected training annotations in 20 images.",
        "",
        "## Review outcomes",
        "",
        "| Decision | Count | Share |", "|---|---:|---:|",
    ]
    for d, count in summary["decision_counts"].items():
        lines.append(f"| {d} | {count} | {pct(count, a['reviewed']):.1f}% |")
    lines += [
        "", "## Day 27 versus Day 28",
        "",
        f"- Accept versus further-review agreement: {a['binary_agreement']}/{a['reviewed']} "
        f"({a['binary_agreement_pct']:.1f}%).",
        f"- Harmonized five-category agreement: {a['harmonized_agreement']}/{a['reviewed']} "
        f"({a['harmonized_agreement_pct']:.1f}%).",
        "- Harmonized mapping is defined in analysis_summary.json (not an exact comparison of "
        "the original, different label vocabularies).",
        "- Neither agreement measure represents independent inter-rater reliability or annotation accuracy.",
        "", "| Group | Reviewed | Accepted | Further review |",
        "|---|---:|---:|---:|",
    ]
    for g, m in summary["by_group"].items():
        lines.append(f"| {g} | {m['reviewed']} | {m['accepted']} | {m['needs_review']} |")
    lines += [
        "", "## Changed harmonized decisions",
        "", "| ID | Day 27 (original) | Day 27 (mapped) | Day 28 |",
        "|---|---|---|---|",
    ]
    for r in rows:
        if not r["harmonized_agreement"]:
            lines.append(f"| {r['task_id']} | {r['day27_status']} | "
                         f"{r['day27_harmonized']} | {r['day28_decision']} |")
    lines += [
        "", "## Advisory next actions", "",
        f"- Class rubric check: {summary['class_check_candidates']} cases (includes both).",
        f"- Box extent check: {summary['box_check_candidates']} cases (includes both).",
        f"- Unclear evidence / expert review: {summary['unclear_candidates']} cases.",
        "- One case may be counted in both class and box checks.",
        "- See review_priority_queue.csv for the unique cases and evidence notes.",
        "- Do not edit labels based on this report alone.",
        "", "## Limitations", "", LIMITATION, "",
    ]
    return "\n".join(lines)


def save_analysis(out, rows, summary):
    prepare.require(not out.exists(), f"Analysis already exists: {out}. Preserve or rename it before rerunning.")
    stage = Path(tempfile.mkdtemp(prefix=".day28_analysis_", dir=out.parent))
    try:
        columns = (*prepare.FIELDS, "reviewer", "day28_decision", "evidence_notes",
                   "day27_harmonized", "day27_disposition", "day28_disposition",
                   "binary_agreement", "harmonized_agreement", "recommended_action")
        prepare.write_csv(stage / "review_comparison.csv", rows, columns)
        queue = [r for r in rows if r["day28_decision"] != "accept"]
        prepare.write_csv(stage / "review_priority_queue.csv", queue, columns)
        breakdown = [dict(decision=d, count=c, total=len(rows), share_pct=pct(c, len(rows)))
                     for d, c in summary["decision_counts"].items()]
        prepare.write_csv(stage / "decision_breakdown.csv", breakdown,
                          ("decision", "count", "total", "share_pct"))
        for key, filename in (("by_group", "group_breakdown.csv"),
                              ("by_geometry", "geometry_breakdown.csv")):
            records = [dict(category=k, **m) for k, m in summary[key].items()]
            prepare.write_csv(stage / filename, records, tuple(records[0]))
        transition_rows = [dict(day27=a, day28=b, count=c)
                           for a, d in summary["harmonized_transitions"].items()
                           for b, c in d.items()]
        prepare.write_csv(stage / "harmonized_transitions.csv", transition_rows,
                          ("day27", "day28", "count"))
        binary_rows = [dict(day27=a, day28=b, count=c)
                       for a, d in summary["binary_transitions"].items() for b, c in d.items()]
        prepare.write_csv(stage / "binary_transitions.csv", binary_rows, ("day27", "day28", "count"))
        (stage / "analysis_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        (stage / "analysis_report.md").write_text(build_markdown(summary, rows), encoding="utf-8")
        prepare.require(not out.exists(), "Analysis directory appeared during generation.")
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Recheck sources and exports; do not save reports.")
    args = p.parse_args()
    print("===== AUTOINSPECT AI - DAY 28 CRACK REVIEW ANALYSIS =====")
    # Reuse the exact source verification path used to generate the review HTML.
    manifest, _, settings = prepare.prepare_inputs()
    rows, file_hash = validate_export(PACKET, manifest, settings)
    summary = build_analysis(rows, settings, file_hash)
    print("Original training label digest:", settings["source_training_label_digest_sha256"])
    print("Original training labels and both source subset manifests: verified.")
    print("Review packet and completed export: verified.")
    print("Review method: AI-assisted follow-up (not independent human verification).")
    print(f"Reviewed: {len(rows)} annotations in {summary['reviewed_images']} images")
    for d, c in summary["decision_counts"].items():
        print(f"  {d:22s} {c:2d} ({pct(c, len(rows)):.1f}%)")
    a = summary["overall"]
    print(f"Accept/review agreement: {a['binary_agreement']}/{len(rows)} ({a['binary_agreement_pct']:.1f}%)")
    print(f"Harmonized agreement: {a['harmonized_agreement']}/{len(rows)} ({a['harmonized_agreement_pct']:.1f}%)")
    print("Changed harmonized decisions:", ", ".join(summary["changed_harmonized_decision_ids"]) or "None")
    print("Further review:", a["needs_review"], "cases (not confirmed errors).")
    if args.dry_run:
        print("Dry run completed successfully. No analysis reports created; no labels changed.")
    else:
        save_analysis(OUTPUT, rows, summary)
        print("Analysis reports saved:", OUTPUT)
        print("Day 28 analysis completed successfully. No labels changed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"Day 28 analysis stopped: {e}") from None
