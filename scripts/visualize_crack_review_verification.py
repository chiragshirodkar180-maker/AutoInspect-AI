"""AutoInspect AI Day 28: statistical charts for the AI-assisted crack review.

Reconciles every analysis report with the original review export and the
seeded Day 27 selection. Reads reports only (no model or training images).
The earlier Day 28 analysis performed the live training-label integrity check.
No original labels or review files are modified.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

import analyze_crack_review_verification as analysis

prepare = analysis.prepare
require = prepare.require
PACKET = analysis.PACKET
INPUT = analysis.OUTPUT
OUTPUT = PACKET / "charts"
DECISIONS = analysis.DECISIONS
LABELS = ("Accept existing annotation", "Bounding box review", "Damage class review",
          "Both class and box review", "Unclear / expert review")
SHORT_LABELS = ("Accept", "Box\nreview", "Class\nreview", "Both\nreview", "Unclear")
SHORT = dict(zip(DECISIONS, (s.replace("\n", " ") for s in SHORT_LABELS)))
STRATA = analysis.STRATA
STRATA_LABELS = ("Small and thin", "Small only", "Thin only", "Neither")
COLORS = ("#159e98", "#7192b3", "#d68a40", "#c65b50", "#8796a6")
INK, GRAY, TEAL, ORANGE, BLUE = "#18324c", "#607387", COLORS[0], COLORS[2], COLORS[1]
SUBTITLE = "Day 28 | AI-assisted follow-up | Targeted review: 20 annotations in 20 images"
NOTE = ("Targeted sample: 14 priority and 6 comparison cases. Not independent human/expert "
        "verification or a dataset-wide annotation error estimate.")
FILES = (
    "crack_review_outcomes.png", "crack_review_by_group.png",
    "crack_review_by_geometry.png", "crack_binary_transitions.png",
    "crack_harmonized_transitions.png", "crack_review_agreement.png",
    "crack_expert_review_candidates.png", "crack_changed_decisions.png",
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def compare_csv(path, expected):
    actual = prepare.read_csv(path)
    normalized = [{k: "" if v is None else str(v) for k, v in r.items()} for r in expected]
    require(actual == normalized, f"Analysis CSV differs from recomputed results: {path.name}")


def load_analysis(packet, report_dir, source):
    """Rebuild review-only statistics independently of the saved summary."""
    settings = load_json(packet / "review_settings.json")
    require(settings["day"] == 28 and settings["split"] == "train"
            and settings["seed"] == prepare.SEED and settings["queue_size"] == 20
            and settings["priority_cases"] == 14 and settings["comparison_cases"] == 6
            and settings["decisions"] == list(DECISIONS)
            and settings["prior_judgments_hidden_on_review_page"] is True
            and settings["source_image_bytes_not_fingerprinted_on_day27"] is True,
            "Unexpected Day 28 review settings.")
    require(settings["source_training_label_digest_sha256"] == prepare.previous.LABEL_HASH,
            "Original training label digest metadata differs.")
    require(prepare.digest(source) == settings["source_review_csv_sha256"],
            "Day 27 source review file digest differs.")
    selected = prepare.pick_cases(prepare.read_csv(source))
    manifest = prepare.read_csv(packet / "review_manifest.csv")
    require(len(manifest) == len(selected) == 20, "Unexpected number of manifest rows.")
    for i, (m, (old, group)) in enumerate(zip(manifest, selected), 1):
        require(set(m) == set(prepare.FIELDS), "Manifest columns differ.")
        require(m["task_id"] == f"V{i:03d}" and m["group"] == group
                and m["day27_status"] == old["review_status"]
                and all(m[k] == old[k] for k in
                        ("review_id", "image", "annotation_index", "geometry_stratum")),
                f"Seeded selection differs at V{i:03d}.")
        for k in ("annotation_index", "width", "height"):
            m[k] = int(m[k])
        for k in ("x_center", "y_center", "box_width", "box_height"):
            m[k] = float(m[k])
    payload = dict(manifest=manifest,
                   source_label_digest=settings["source_training_label_digest_sha256"],
                   review_csv_digest=settings["source_review_csv_sha256"])
    computed = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    require(computed == settings["packet_id"], "Review packet hash does not match.")
    rows, decision_hash = analysis.validate_export(packet, manifest, settings)
    computed_summary = analysis.build_analysis(rows, settings, decision_hash)
    summary = load_json(report_dir / "analysis_summary.json")
    require(summary == computed_summary, "Saved summary differs from recomputed review results.")

    # Validate the seven CSVs plus the summary and Markdown report, without rewriting them.
    compare_csv(report_dir / "review_comparison.csv", rows)
    queue = [r for r in rows if r["day28_decision"] != "accept"]
    compare_csv(report_dir / "review_priority_queue.csv", queue)
    compare_csv(report_dir / "decision_breakdown.csv",
                [dict(decision=d, count=c, total=len(rows), share_pct=analysis.pct(c, len(rows)))
                 for d, c in summary["decision_counts"].items()])
    for key, name in (("by_group", "group_breakdown.csv"), ("by_geometry", "geometry_breakdown.csv")):
        compare_csv(report_dir / name, [dict(category=k, **m) for k, m in summary[key].items()])
    for key, name in (("harmonized_transitions", "harmonized_transitions.csv"),
                      ("binary_transitions", "binary_transitions.csv")):
        compare_csv(report_dir / name, [dict(day27=a, day28=b, count=c)
                                       for a, row in summary[key].items() for b, c in row.items()])
    require((report_dir / "analysis_report.md").read_text(encoding="utf-8-sig")
            == analysis.build_markdown(summary, rows),
            "Saved Markdown report differs from recomputed review results.")
    return summary, rows


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def header(title, note=NOTE, *, left=.12, bottom=.19, size=(12, 6.8), top=.77):
    fig, ax = plt.subplots(figsize=size)
    fig.suptitle("AutoInspect AI - " + title, x=.055, y=.962, ha="left",
                 weight="bold", fontsize=20)
    fig.text(.055, .883, SUBTITLE, color=GRAY, fontsize=11)
    # Wrap by words, rather than relying on backend-specific automatic wrapping.
    import textwrap
    fig.text(.055, .045, textwrap.fill(note, width=120), color=GRAY, fontsize=9.5,
             va="bottom", linespacing=1.4)
    fig.subplots_adjust(left=left, right=.96, top=top, bottom=bottom)
    return fig, ax


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#dce5ed", linewidth=.8)
    ax.set_axisbelow(True)
    if axis == "y":
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def save(fig, target, name):
    fig.savefig(target / name, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved: {name}")


def horizontal(ax, labels, values, colors, annotations, *, limit=None):
    y = np.arange(len(labels))
    bars = ax.barh(y, values, color=colors, height=.64)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    limit = limit or (max(values) * 1.30 + 1)
    ax.set_xlim(0, limit)
    for b, value, text in zip(bars, values, annotations):
        ax.text(value + limit * .018, b.get_y() + b.get_height()/2, text,
                va="center", fontsize=11)
    ax.set_xlabel("Reviewed annotations")
    grid(ax, "x")


def stacked(ax, labels, metrics):
    x = np.arange(len(labels))
    good = [m["accepted"] for m in metrics]
    bad = [m["needs_review"] for m in metrics]
    totals = [m["reviewed"] for m in metrics]
    a = ax.bar(x, good, .53, color=TEAL, label="Accept")
    b = ax.bar(x, bad, .53, bottom=good, color=ORANGE, label="Further review")
    for bars, vals in ((a, good), (b, bad)):
        ax.bar_label(bars, labels=[str(n) if n else "" for n in vals],
                     label_type="center", color="white", weight="bold", fontsize=13)
    for i, total in enumerate(totals):
        ax.text(i, total + .20, f"n = {total}", ha="center")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Reviewed annotations")
    ax.set_ylim(0, max(totals)*1.22+1)
    ax.legend(loc="upper center", ncol=2, frameon=False)
    grid(ax)


def heatmap(ax, matrix, xlabels, ylabels):
    vals = np.asarray(matrix)
    vmax = max(1, int(vals.max()))
    ax.imshow(vals, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(xlabels)), xlabels)
    ax.set_yticks(np.arange(len(ylabels)), ylabels)
    ax.set_ylabel("Day 27 decision")
    ax.set_xlabel("Day 28 decision", labelpad=10)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, len(xlabels), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(ylabels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            value = int(vals[i, j])
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > vmax*.55 else INK,
                    weight="bold" if value else "normal", fontsize=16)


def plot_all(target, summary, rows):
    setup()
    n = summary["reviewed_annotations"]
    totals = summary["overall"]
    # 1. Mutually exclusive final decisions.
    fig, ax = header("Crack review outcomes", left=.28)
    values = [summary["decision_counts"][d] for d in DECISIONS]
    horizontal(ax, LABELS, values, COLORS, [f"{v} ({100*v/n:.1f}%)" for v in values])
    save(fig, target, FILES[0])

    # 2. Priority vs comparison: counts, not estimates for the original population.
    fig, ax = header("Review outcomes by selection group",
                     "Priority cases were previously flagged; comparison cases were previously accepted. "
                     "The groups are selected, not randomized treatment arms. Further review is not a confirmed error.")
    stacked(ax, ("Priority cases", "Comparison cases"),
            [summary["by_group"][g] for g in analysis.GROUPS])
    save(fig, target, FILES[1])

    # 3. Geometry-stratified follow-up.
    fig, ax = header("Review outcomes by crack geometry",
                     NOTE + " Geometry strata describe projected bounding boxes, not physical damage dimensions.")
    stacked(ax, STRATA_LABELS, [summary["by_geometry"][s] for s in STRATA])
    save(fig, target, FILES[2])

    # 4. Binary transitions on the same 20 annotations.
    fig, ax = header("Accept vs further-review transitions",
                     "Matched cases only. The diagonal shows binary agreement, not model accuracy "
                     "or independent inter-rater reliability.", left=.22, bottom=.22, size=(11, 6.8))
    key = ("accept", "review")
    matrix = [[summary["binary_transitions"][a][b] for b in key] for a in key]
    heatmap(ax, matrix, ("Accept", "Further review"), ("Accept", "Further review"))
    save(fig, target, FILES[3])

    # 5. Five-category transitions after explicit Day 27 label mapping.
    fig, ax = header("Harmonized review decision transitions",
                     "Day 27 original statuses are mapped to the five Day 28 categories. "
                     "Counts are descriptive and reuse the same annotations; this is not independent verification.",
                     left=.19, bottom=.23, size=(12, 7.6))
    matrix = [[summary["harmonized_transitions"][a][b] for b in DECISIONS] for a in DECISIONS]
    heatmap(ax, matrix, SHORT_LABELS, SHORT_LABELS)
    ax.set_ylabel("Day 27 mapped decision")
    save(fig, target, FILES[4])

    # 6. The two agreement definitions have a common denominator.
    fig, ax = header("Day 27 vs Day 28 decision agreement",
                     "Both measures use the same 20 selected cases. Binary agreement collapses all review categories; "
                     "harmonized agreement retains five. Neither measures annotation or model accuracy.",
                     left=.29)
    vals = [totals["binary_agreement"], totals["harmonized_agreement"]]
    y = np.arange(2)
    bars = ax.barh(y, [100*v/n for v in vals], color=(TEAL, BLUE), height=.56)
    ax.set_yticks(y, ("Accept / further review", "Five-category harmonized"))
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlabel("Matched review decisions (%)")
    ax.grid(axis="x", color="#dce5ed")
    ax.set_axisbelow(True)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_width()-2, bar.get_y()+bar.get_height()/2,
                f"{v}/{n} ({100*v/n:.0f}%)", ha="right", va="center",
                color="white", weight="bold", fontsize=13)
    save(fig, target, FILES[5])

    # 7. Advisory actions may overlap (the 'both' category is included twice).
    fig, ax = header("Expert review candidates",
                     "Class and box checks overlap: a 'both' case is included in each. "
                     "These are advisory candidates, not confirmed errors. No labels have been edited.",
                     left=.28)
    vals = [summary["class_check_candidates"], summary["box_check_candidates"],
            summary["unclear_candidates"]]
    horizontal(ax, ("Class rubric check", "Bounding box check", "Unclear evidence"),
               vals, (ORANGE, BLUE, COLORS[-1]), [str(v) for v in vals])
    save(fig, target, FILES[6])

    # 8. Changed harmonized judgments, with the original Day 27 category preserved.
    fig, ax = header("Cases with changed decisions",
                     "Only changes after the explicit five-category mapping are shown. "
                     "Changed judgments are not confirmed annotation errors or label corrections.",
                     left=.055, bottom=.18, top=.78, size=(12, 6.4))
    ax.axis("off")
    changes = [r for r in rows if not r["harmonized_agreement"]]
    data = [[r["task_id"], r["day27_status"].replace("_", " ").title(),
             SHORT[r["day27_harmonized"]].title(), SHORT[r["day28_decision"]].title()]
            for r in changes]
    if data:
        table = ax.table(cellText=data, colLabels=("Case", "Day 27 original", "Day 27 mapped", "Day 28"),
                         colWidths=(.13, .29, .29, .29), cellLoc="center", bbox=(0, .10, 1, .83))
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        for (i, j), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_linewidth(2)
            cell.set_facecolor(INK if i == 0 else ("#eff4f7" if i % 2 else "#e1ebef"))
            cell.get_text().set_color("white" if i == 0 else INK)
            if i == 0 or j == 0:
                cell.get_text().set_weight("bold")
    else:
        ax.text(.5, .5, "No changed harmonized decisions.", ha="center", va="center")
    save(fig, target, FILES[7])


def write_charts(output, summary, rows):
    require(not output.exists(), f"Charts already exist: {output}. Preserve or rename them before rerunning.")
    stage = Path(tempfile.mkdtemp(prefix=".day28_charts_", dir=output.parent))
    try:
        plot_all(stage, summary, rows)
        require({p.name for p in stage.iterdir()} == set(FILES), "Unexpected chart outputs.")
        require(not output.exists(), "Charts directory appeared during rendering.")
        stage.rename(output)
    except BaseException:
        plt.close("all")
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate reports without generating charts.")
    args = parser.parse_args()
    print("===== AUTOINSPECT AI - DAY 28 CRACK REVIEW VISUALIZATION =====")
    summary, rows = load_analysis(PACKET, INPUT, prepare.RUN / "review_completed.csv")
    print("Day 27 review hash, seeded selection and Day 28 packet identity: verified.")
    print("All nine analysis reports match recomputed review results.")
    print("Original label digest metadata: matches Day 27 (no live dataset rescan).")
    print("Reviewed annotations:", summary["reviewed_annotations"])
    print("Accepted:", summary["overall"]["accepted"])
    print("Further review:", summary["overall"]["needs_review"])
    print("Accept/review agreement:", summary["overall"]["binary_agreement_pct"], "%")
    print("Harmonized decision agreement:", summary["overall"]["harmonized_agreement_pct"], "%")
    print("AI-assisted targeted review; not independent validation or a dataset-wide error estimate.")
    if args.dry_run:
        print("Dry run completed successfully. No charts created.")
        return
    write_charts(OUTPUT, summary, rows)
    print("Charts saved:", OUTPUT)
    print("Day 28 visualization completed successfully. Original labels unchanged.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"Day 28 visualization stopped: {e}") from None
