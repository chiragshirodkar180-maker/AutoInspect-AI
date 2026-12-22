from pathlib import Path
from collections import Counter
import csv


BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = BASE_DIR / "data" / "datasets" / "yolo"

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "analysis"

CLASS_NAMES = [
    "dent",
    "scratch",
    "crack",
    "glass shatter",
    "lamp broken",
    "tire flat"
]


def analyze_split(split):

    labels_dir = DATASET_DIR / "labels" / split

    label_files = sorted(labels_dir.glob("*.txt"))

    if not label_files:

        raise FileNotFoundError(
            f"No labels found in {labels_dir}"
        )

    annotation_counts = Counter()

    image_counts = Counter()

    for label_file in label_files:

        image_classes = set()

        lines = label_file.read_text().splitlines()

        for line in lines:

            if not line.strip():
                continue

            class_id = int(line.split()[0])

            if class_id not in range(len(CLASS_NAMES)):

                raise ValueError(
                    f"Invalid class ID in {label_file}"
                )

            annotation_counts[class_id] += 1

            image_classes.add(class_id)

        image_counts.update(image_classes)

    total_annotations = sum(annotation_counts.values())

    if total_annotations == 0:
        raise ValueError(f"No annotations in {split}")

    print(f"\n===== {split.upper()} DATASET =====")

    print("Total label files:", len(label_files))
    print("Total annotations:", total_annotations)

    records = []

    for class_id, name in enumerate(CLASS_NAMES):

        annotations = annotation_counts[class_id]

        images = image_counts[class_id]

        percentage = (
            annotations / total_annotations
        ) * 100

        print(
            f"{name:15} | "
            f"Annotations: {annotations:5} | "
            f"Images: {images:5} | "
            f"Share: {percentage:.2f}%"
        )

        records.append({
            "split": split,
            "class_id": class_id,
            "category": name,
            "annotations": annotations,
            "images": images,
            "percentage": round(percentage, 2)
        })

    return records


def main():

    print("===== AUTOINSPECT AI =====")
    print("Class imbalance analysis")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_records = analyze_split("train")

    val_records = analyze_split("val")

    largest = max(
        train_records,
        key=lambda item: item["annotations"]
    )

    smallest = min(
        train_records,
        key=lambda item: item["annotations"]
    )

    print("\n===== IMBALANCE REPORT =====")

    print("Most common class:", largest["category"])

    print("Least common class:", smallest["category"])

    if smallest["annotations"] > 0:

        ratio = (
            largest["annotations"]
            / smallest["annotations"]
        )

        print("Imbalance ratio:", round(ratio, 2))

    else:

        print("At least one class is missing.")

    report_path = OUTPUT_DIR / "class_balance.csv"

    all_records = train_records + val_records

    with report_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "split",
                "class_id",
                "category",
                "annotations",
                "images",
                "percentage"
            ]
        )

        writer.writeheader()

        writer.writerows(all_records)

    print("\nReport saved at:", report_path)

    print("Class imbalance analysis completed!")


if __name__ == "__main__":
    main()