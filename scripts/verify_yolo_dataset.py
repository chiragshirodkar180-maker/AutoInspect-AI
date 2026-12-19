
from pathlib import Path
from collections import Counter
import math

BASE_DIR = Path(__file__).resolve().parents[1]

YOLO_DIR = BASE_DIR / "data" / "datasets" / "yolo"

EXPECTED = {
    "train": (2816, 6211),
    "val": (810, 1744),
    "test": (374, 785)
}


def verify_dataset():
    total_errors = 0

    for split in ["train", "val", "test"]:
        image_dir = YOLO_DIR / "images" / split
        label_dir = YOLO_DIR / "labels" / split

        images = [
            path for path in image_dir.iterdir()
            if path.is_file()
        ]

        labels = list(label_dir.glob("*.txt"))

        image_names = {path.stem for path in images}
        label_names = {path.stem for path in labels}

        errors = Counter()
        class_counts = Counter()
        box_count = 0

        errors["Missing labels"] = len(
            image_names - label_names
        )

        errors["Labels without images"] = len(
            label_names - image_names
        )

        for label in labels:

            lines = label.read_text(
                encoding="utf-8"
            ).splitlines()

            for line in lines:
                if not line.strip():
                    continue

                box_count += 1

                try:
                    parts = line.split()

                    if len(parts) != 5:
                        raise ValueError()

                    class_id = int(parts[0])
                    x, y, w, h = map(float, parts[1:])

                    if class_id not in range(6):
                        raise ValueError()

                    if not all(
                        math.isfinite(v) and 0 <= v <= 1
                        for v in [x, y, w, h]
                    ):
                        raise ValueError()

                    if w <= 0 or h <= 0:
                        raise ValueError()

                    if (
                        x - w / 2 < -0.000001
                        or y - h / 2 < -0.000001
                        or x + w / 2 > 1.000001
                        or y + h / 2 > 1.000001
                    ):
                        raise ValueError()

                    class_counts[class_id] += 1

                except ValueError:
                    errors["Invalid annotations"] += 1

        expected_images, expected_boxes = EXPECTED[split]

        if len(images) != expected_images:
            errors["Incorrect image count"] += 1

        if box_count != expected_boxes:
            errors["Incorrect annotation count"] += 1

        split_errors = sum(errors.values())
        total_errors += split_errors

        print(f"\n===== {split.upper()} DATASET =====")
        print("Images:", len(images))
        print("Label files:", len(labels))
        print("Bounding boxes:", box_count)
        print("Errors:", split_errors)

        for name, count in errors.items():
            if count:
                print(f"{name}: {count}")

        print("Class distribution:", dict(class_counts))

    print("\n===== FINAL VERIFICATION =====")
    print("Total errors:", total_errors)

    if total_errors == 0:
        print("YOLO dataset verification successful!")
    else:
        print("Dataset issues detected.")


if __name__ == "__main__":
    verify_dataset()
