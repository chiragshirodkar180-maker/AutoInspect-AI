import csv
import math
from pathlib import Path
from statistics import median

from PIL import Image


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT_DIR / "data" / "datasets" / "yolo"

OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "analysis"

CLASS_NAMES = {
    0: "dent",
    1: "scratch",
    2: "crack",
    3: "glass shatter",
    4: "lamp broken",
    5: "tire flat",
}

SPLITS = ["train", "val"]

RESOLUTIONS = [320, 480, 640]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

SMALL_AREA_THRESHOLD = 32 * 32

THIN_SIDE_THRESHOLD = 16


def analyze_split(split):

    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    if not image_dir.exists() or not label_dir.exists():
        raise FileNotFoundError(
            f"Dataset split not found: {split}"
        )

    image_files = {
        path.stem: path
        for path in image_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    }

    label_files = sorted(label_dir.glob("*.txt"))

    if set(image_files) != {
        path.stem for path in label_files
    }:
        raise ValueError(
            f"Image and label mismatch in {split}"
        )

    records = []

    print(f"\nAnalyzing {split} dataset...")
    print("Images:", len(image_files))
    print("Label files:", len(label_files))

    for label_path in label_files:

        image_path = image_files[label_path.stem]

        with Image.open(image_path) as image:
            image_width, image_height = image.size

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        for line_number, line in enumerate(lines, 1):

            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(
                    f"Invalid label: "
                    f"{label_path}, line {line_number}"
                )

            class_id = int(parts[0])

            x_center, y_center, width, height = map(
                float, parts[1:]
            )

            if class_id not in CLASS_NAMES:
                raise ValueError(
                    f"Invalid class ID in {label_path}"
                )

            coordinates = [
                x_center,
                y_center,
                width,
                height,
            ]

            if not all(
                math.isfinite(value)
                for value in coordinates
            ):
                raise ValueError(
                    f"Invalid coordinates in {label_path}"
                )

            if not (
                0 <= x_center <= 1
                and 0 <= y_center <= 1
                and 0 < width <= 1
                and 0 < height <= 1
            ):
                raise ValueError(
                    f"Invalid bounding box in {label_path}"
                )

            box_width = width * image_width
            box_height = height * image_height

            box_area = box_width * box_height

            area_percentage = width * height * 100

            record = {
                "split": split,
                "image": image_path.name,
                "class_id": class_id,
                "category": CLASS_NAMES[class_id],
                "image_width": image_width,
                "image_height": image_height,
                "box_width": round(box_width, 4),
                "box_height": round(box_height, 4),
                "box_area": round(box_area, 4),
                "image_area_percentage": round(
                    area_percentage, 6
                ),
            }

            for resolution in RESOLUTIONS:

                scale = min(
                    resolution / image_width,
                    resolution / image_height,
                )

                resized_width = box_width * scale
                resized_height = box_height * scale

                resized_area = (
                    resized_width * resized_height
                )

                record[f"width_{resolution}"] = round(
                    resized_width, 6
                )

                record[f"height_{resolution}"] = round(
                    resized_height, 6
                )

                record[f"area_{resolution}"] = round(
                    resized_area, 6
                )

            records.append(record)

    print("Annotations analyzed:", len(records))

    return records


def create_summary(records):

    summary = []

    for split in SPLITS:

        for class_id, category in CLASS_NAMES.items():

            class_records = [
                record
                for record in records
                if record["split"] == split
                and record["class_id"] == class_id
            ]

            total = len(class_records)

            if total == 0:
                continue

            for resolution in RESOLUTIONS:

                widths = [
                    record[f"width_{resolution}"]
                    for record in class_records
                ]

                heights = [
                    record[f"height_{resolution}"]
                    for record in class_records
                ]

                areas = [
                    record[f"area_{resolution}"]
                    for record in class_records
                ]

                small_count = sum(
                    area < SMALL_AREA_THRESHOLD
                    for area in areas
                )

                thin_count = sum(
                    min(width, height)
                    < THIN_SIDE_THRESHOLD
                    for width, height in zip(
                        widths, heights
                    )
                )

                summary.append({
                    "split": split,
                    "class_id": class_id,
                    "category": category,
                    "resolution": resolution,
                    "annotations": total,
                    "median_width": round(
                        median(widths), 2
                    ),
                    "median_height": round(
                        median(heights), 2
                    ),
                    "median_area": round(
                        median(areas), 2
                    ),
                    "small_boxes": small_count,
                    "small_percentage": round(
                        small_count / total * 100, 2
                    ),
                    "thin_boxes": thin_count,
                    "thin_percentage": round(
                        thin_count / total * 100, 2
                    ),
                })

    return summary


def save_csv(records, output_path):

    if not records:
        raise ValueError("No records available")

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)


def print_resolution_summary(records):

    print("\n===== RESOLUTION ANALYSIS =====")

    for split in SPLITS:

        split_records = [
            record
            for record in records
            if record["split"] == split
        ]

        total = len(split_records)

        print(f"\nDataset: {split}")

        for resolution in RESOLUTIONS:

            small_count = sum(
                record[f"area_{resolution}"]
                < SMALL_AREA_THRESHOLD
                for record in split_records
            )

            thin_count = sum(
                min(
                    record[f"width_{resolution}"],
                    record[f"height_{resolution}"]
                ) < THIN_SIDE_THRESHOLD
                for record in split_records
            )

            print(f"\nInput resolution: {resolution}")

            print(
                f"Small boxes: {small_count}/{total} "
                f"({small_count / total * 100:.2f}%)"
            )

            print(
                f"Thin boxes: {thin_count}/{total} "
                f"({thin_count / total * 100:.2f}%)"
            )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_records = []

    print(
        "===== AUTOINSPECT AI - BOUNDING BOX ANALYSIS ====="
    )

    for split in SPLITS:
        all_records.extend(analyze_split(split))

    summary = create_summary(all_records)

    details_path = (
        OUTPUT_DIR / "bounding_box_details.csv"
    )

    summary_path = (
        OUTPUT_DIR / "bounding_box_summary.csv"
    )

    save_csv(all_records, details_path)

    save_csv(summary, summary_path)

    print_resolution_summary(all_records)

    print("\n===== FINAL ANALYSIS REPORT =====")

    print("Total annotations:", len(all_records))

    print("Summary records:", len(summary))

    print("Details report:", details_path)

    print("Summary report:", summary_path)

    print(
        "Bounding box analysis completed successfully!"
    )


if __name__ == "__main__":
    main()