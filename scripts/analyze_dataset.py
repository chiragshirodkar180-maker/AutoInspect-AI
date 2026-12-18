
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    BASE_DIR / "data" / "datasets" / "raw"
    / "CarDD_release" / "CarDD_COCO"
)

ANNOTATION_DIR = DATASET_DIR / "annotations"


def analyze_dataset():
    total_images = 0
    total_annotations = 0

    print("=" * 50)
    print("AUTOINSPECT AI - DATASET ANALYSIS")
    print("=" * 50)

    for split in ["train", "val", "test"]:

        json_path = (
            ANNOTATION_DIR / f"instances_{split}2017.json"
        )

        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        images = data["images"]
        annotations = data["annotations"]
        categories = data["categories"]

        category_map = {
            category["id"]: category["name"]
            for category in categories
        }

        category_counts = Counter(
            annotation["category_id"]
            for annotation in annotations
        )

        image_dir = DATASET_DIR / f"{split}2017"

        missing_images = sum(
            not (image_dir / img["file_name"]).is_file()
            for img in images
        )

        print(f"\n{split.upper()} DATASET")
        print("-" * 50)
        print(f"Images: {len(images)}")
        print(f"Annotations: {len(annotations)}")
        print(f"Damage categories: {len(categories)}")
        print(f"Missing images: {missing_images}")

        print("\nDamage distribution:")

        for category_id, name in category_map.items():
            count = category_counts[category_id]
            print(f"ID {category_id} - {name}: {count}")

        total_images += len(images)
        total_annotations += len(annotations)

    print("\n" + "=" * 50)
    print("FINAL DATASET SUMMARY")
    print("=" * 50)
    print(f"Total images: {total_images}")
    print(f"Total annotations: {total_annotations}")
    print("=" * 50)


if __name__ == "__main__":
    analyze_dataset()
