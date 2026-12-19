
import json
import math
from pathlib import Path
from collections import Counter
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    BASE_DIR / "data" / "datasets" / "raw"
    / "CarDD_release" / "CarDD_COCO"
)

ANNOTATION_DIR = DATASET_DIR / "annotations"


def validate_dataset():
    total_errors = 0

    for split in ["train", "val", "test"]:
        print(f"\nValidating {split.upper()} dataset...")

        json_path = (
            ANNOTATION_DIR / f"instances_{split}2017.json"
        )

        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        images = {
            image["id"]: image for image in data["images"]
        }

        categories = {
            category["id"] for category in data["categories"]
        }

        errors = Counter()

        # Check every image
        for index, image in enumerate(images.values(), 1):
            image_path = (
                DATASET_DIR / f"{split}2017"
                / image["file_name"]
            )

            if not image_path.is_file():
                errors["Missing images"] += 1
                continue

            try:
                with Image.open(image_path) as img:
                    img.load()

                    if img.size != (
                        image["width"], image["height"]
                    ):
                        errors["Incorrect dimensions"] += 1

            except Exception:
                errors["Unreadable images"] += 1

            if index % 500 == 0:
                print(f"Checked {index} images...")

        # Check every annotation
        for annotation in data["annotations"]:
            image_id = annotation["image_id"]
            category_id = annotation["category_id"]

            if image_id not in images:
                errors["Invalid image IDs"] += 1
                continue

            if category_id not in categories:
                errors["Invalid category IDs"] += 1

            image = images[image_id]
            bbox = annotation.get("bbox", [])

            if len(bbox) != 4:
                errors["Invalid bounding box format"] += 1
                continue

            x, y, w, h = bbox

            if not all(math.isfinite(v) for v in bbox):
                errors["Invalid bounding box values"] += 1
                continue

            if w <= 0 or h <= 0:
                errors["Invalid bounding box size"] += 1
                continue

            if (
                x < -0.0001
                or y < -0.0001
                or x + w > image["width"] + 0.0001
                or y + h > image["height"] + 0.0001
            ):
                errors["Out-of-bound boxes"] += 1

        split_errors = sum(errors.values())
        total_errors += split_errors

        print("Total images:", len(images))
        print("Total annotations:", len(data["annotations"]))
        print("Total errors:", split_errors)

        if errors:
            for name, count in errors.items():
                print(f"{name}: {count}")
        else:
            print("Validation successful!")

    print("\n===== FINAL VALIDATION REPORT =====")
    print("Total errors:", total_errors)

    if total_errors == 0:
        print("Dataset validation completed successfully!")
    else:
        print("Dataset issues detected. Review required.")


if __name__ == "__main__":
    validate_dataset()
