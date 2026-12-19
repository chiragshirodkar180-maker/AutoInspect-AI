
import json
import shutil
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parents[1]

COCO_DIR = (
    BASE_DIR / "data" / "datasets" / "raw"
    / "CarDD_release" / "CarDD_COCO"
)

YOLO_DIR = BASE_DIR / "data" / "datasets" / "yolo"


def convert_bbox(bbox, image_width, image_height):
    x, y, w, h = bbox

    # Keep coordinates within image boundaries
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(image_width, x + w)
    y2 = min(image_height, y + h)

    x_center = (x1 + x2) / 2 / image_width
    y_center = (y1 + y2) / 2 / image_height

    width = (x2 - x1) / image_width
    height = (y2 - y1) / image_height

    return x_center, y_center, width, height


def convert_dataset():
    total_images = 0
    total_labels = 0
    expected_categories = None

    for split in ["train", "val", "test"]:

        print(f"\nConverting {split.upper()} dataset...")

        json_path = (
            COCO_DIR / "annotations"
            / f"instances_{split}2017.json"
        )

        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        categories = sorted(
            data["categories"],
            key=lambda category: category["id"]
        )

        category_pairs = [
            (category["id"], category["name"])
            for category in categories
        ]

        if expected_categories is None:
            expected_categories = category_pairs
        elif category_pairs != expected_categories:
            raise ValueError("Inconsistent category mapping")

        category_mapping = {
            category["id"]: index
            for index, category in enumerate(categories)
        }

        image_output = YOLO_DIR / "images" / split
        label_output = YOLO_DIR / "labels" / split

        image_output.mkdir(parents=True, exist_ok=True)
        label_output.mkdir(parents=True, exist_ok=True)

        annotations_by_image = defaultdict(list)

        for annotation in data["annotations"]:
            annotations_by_image[
                annotation["image_id"]
            ].append(annotation)

        used_names = set()
        split_labels = 0

        for index, image in enumerate(data["images"], 1):

            filename = image["file_name"]
            stem = Path(filename).stem

            if Path(filename).name != filename:
                raise ValueError("Unexpected image path")

            if stem.lower() in used_names:
                raise ValueError(f"Duplicate filename: {stem}")

            used_names.add(stem.lower())

            source = COCO_DIR / f"{split}2017" / filename
            destination = image_output / filename

            shutil.copy2(source, destination)

            label_path = label_output / f"{stem}.txt"

            lines = []

            for annotation in annotations_by_image[image["id"]]:

                class_id = category_mapping[
                    annotation["category_id"]
                ]

                x, y, w, h = convert_bbox(
                    annotation["bbox"],
                    image["width"],
                    image["height"]
                )

                if w <= 0 or h <= 0:
                    raise ValueError("Invalid converted box")

                lines.append(
                    f"{class_id} {x:.8f} {y:.8f} "
                    f"{w:.8f} {h:.8f}"
                )

                split_labels += 1

            label_path.write_text(
                "\n".join(lines),
                encoding="utf-8"
            )

            if index % 500 == 0:
                print(f"Converted {index} images...")

        total_images += len(data["images"])
        total_labels += split_labels

        print("Images converted:", len(data["images"]))
        print("Annotations converted:", split_labels)

    print("\n===== YOLO CONVERSION REPORT =====")
    print("Total images:", total_images)
    print("Total annotations:", total_labels)

    print("\nClass mapping:")

    for index, (_, name) in enumerate(expected_categories):
        print(f"{index}: {name}")

    print("\nYOLO conversion completed successfully!")


if __name__ == "__main__":
    convert_dataset()
