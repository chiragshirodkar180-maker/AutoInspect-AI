import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]

ANALYSIS_DIR = (
    ROOT_DIR / "data" / "processed" / "analysis"
)

SUMMARY_PATH = (
    ANALYSIS_DIR / "bounding_box_summary.csv"
)

DETAILS_PATH = (
    ANALYSIS_DIR / "bounding_box_details.csv"
)

CATEGORIES = [
    "dent",
    "scratch",
    "crack",
    "glass shatter",
    "lamp broken",
    "tire flat",
]

RESOLUTIONS = [320, 480, 640]

COLORS = [
    "#2563eb",
    "#0d9488",
    "#f59e0b",
]


def load_csv(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Report not found: {file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return list(csv.DictReader(file))


def save_figure(fig, file_name):

    output_path = ANALYSIS_DIR / file_name

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Graph saved:", output_path)


def create_resolution_comparison(summary):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    metrics = [
        ("small_boxes", "Small Bounding Boxes"),
        ("thin_boxes", "Thin Bounding Boxes"),
    ]

    for ax, (metric, title) in zip(axes, metrics):

        for split, color in [
            ("train", "#2563eb"),
            ("val", "#0d9488"),
        ]:

            percentages = []

            for resolution in RESOLUTIONS:

                selected = [
                    row
                    for row in summary
                    if row["split"] == split
                    and int(row["resolution"])
                    == resolution
                ]

                total = sum(
                    int(row["annotations"])
                    for row in selected
                )

                count = sum(
                    int(row[metric])
                    for row in selected
                )

                percentage = (
                    count / total * 100
                    if total else 0
                )

                percentages.append(percentage)

            ax.plot(
                RESOLUTIONS,
                percentages,
                marker="o",
                linewidth=2.5,
                color=color,
                label=split.capitalize(),
            )

        ax.set_title(
            title,
            fontsize=13,
            fontweight="bold"
        )

        ax.set_xlabel("Input Resolution (pixels)")

        ax.set_ylabel("Percentage of Annotations")

        ax.set_xticks(RESOLUTIONS)

        ax.set_ylim(0, 105)

        ax.grid(
            alpha=0.25,
            linestyle="--"
        )

        ax.legend()

    fig.suptitle(
        "AutoInspect AI - Resolution Analysis",
        fontsize=17,
        fontweight="bold"
    )

    fig.tight_layout()

    save_figure(
        fig,
        "bounding_box_resolution_comparison.png"
    )


def create_class_comparison(summary):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 10)
    )

    positions = np.arange(len(CATEGORIES))

    bar_width = 0.25

    metrics = [
        (
            "small_percentage",
            "Small Bounding Boxes"
        ),
        (
            "thin_percentage",
            "Thin Bounding Boxes"
        ),
    ]

    for row_index, split in enumerate(
        ["train", "val"]
    ):

        for col_index, (metric, title) in enumerate(
            metrics
        ):

            ax = axes[row_index, col_index]

            for index, resolution in enumerate(
                RESOLUTIONS
            ):

                values = []

                for category in CATEGORIES:

                    matched = next(
                        (
                            row
                            for row in summary
                            if row["split"] == split
                            and row["category"] == category
                            and int(row["resolution"])
                            == resolution
                        ),
                        None
                    )

                    if matched is None:
                        raise ValueError(
                            f"Missing summary: "
                            f"{split}, {category}, "
                            f"{resolution}"
                        )

                    values.append(
                        float(matched[metric])
                    )

                offset = (
                    index - 1
                ) * bar_width

                ax.bar(
                    positions + offset,
                    values,
                    width=bar_width,
                    color=COLORS[index],
                    label=f"{resolution}px"
                )

            ax.set_title(
                f"{split.capitalize()} - {title}",
                fontweight="bold"
            )

            ax.set_xticks(positions)

            ax.set_xticklabels(
                CATEGORIES,
                rotation=25,
                ha="right"
            )

            ax.set_ylabel("Percentage (%)")

            ax.set_ylim(0, 105)

            ax.grid(
                axis="y",
                alpha=0.25
            )

            ax.set_axisbelow(True)

            ax.legend()

    fig.suptitle(
        "AutoInspect AI - Class-wise Damage Size Analysis",
        fontsize=17,
        fontweight="bold"
    )

    fig.tight_layout()

    save_figure(
        fig,
        "bounding_box_class_comparison.png"
    )


def create_area_distribution(details):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 6)
    )

    for ax, split in zip(
        axes,
        ["train", "val"]
    ):

        area_values = []

        for category in CATEGORIES:

            values = [
                float(row["image_area_percentage"])
                for row in details
                if row["split"] == split
                and row["category"] == category
            ]

            area_values.append(values)

        boxplot = ax.boxplot(
            area_values,
            patch_artist=True,
            showfliers=False
        )

        for box in boxplot["boxes"]:
            box.set_facecolor("#93c5fd")
            box.set_edgecolor("#2563eb")

        for line in boxplot["medians"]:
            line.set_color("#dc2626")
            line.set_linewidth(2)

        ax.set_title(
            f"{split.capitalize()} Dataset",
            fontweight="bold"
        )

        ax.set_xticks(
            range(1, len(CATEGORIES) + 1)
        )

        ax.set_xticklabels(
            CATEGORIES,
            rotation=25,
            ha="right"
        )

        ax.set_ylabel(
            "Bounding Box Area (% of Image)"
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

    fig.suptitle(
        "AutoInspect AI - Damage Area Distribution",
        fontsize=17,
        fontweight="bold"
    )

    fig.tight_layout()

    save_figure(
        fig,
        "bounding_box_area_distribution.png"
    )


def print_class_summary(summary):

    print("\n===== TRAINING ANALYSIS AT 320px =====")

    print(
        f"{'Category':<18}"
        f"{'Small (%)':>12}"
        f"{'Thin (%)':>12}"
    )

    print("-" * 42)

    for category in CATEGORIES:

        row = next(
            item
            for item in summary
            if item["split"] == "train"
            and item["category"] == category
            and int(item["resolution"]) == 320
        )

        print(
            f"{category:<18}"
            f"{float(row['small_percentage']):>12.2f}"
            f"{float(row['thin_percentage']):>12.2f}"
        )


def main():

    print(
        "===== AUTOINSPECT AI - VISUALIZATION ====="
    )

    summary = load_csv(SUMMARY_PATH)

    details = load_csv(DETAILS_PATH)

    print("Summary records:", len(summary))

    print("Annotation records:", len(details))

    create_resolution_comparison(summary)

    create_class_comparison(summary)

    create_area_distribution(details)

    print_class_summary(summary)

    print(
        "\nBounding box visualization "
        "completed successfully!"
    )


if __name__ == "__main__":
    main()