from pathlib import Path
from collections import Counter
import random
import shutil
import yaml


BASE_DIR = Path(__file__).resolve().parents[1]

SOURCE_DIR = BASE_DIR / "data" / "datasets" / "yolo"

OUTPUT_DIR = (
    BASE_DIR / "data" / "datasets" / "yolo_balanced"
)

TARGET_IMAGES = 282

RANDOM_SEED = 42

CLASS_NAMES = [
    "dent",
    "scratch",
    "crack",
    "glass shatter",
    "lamp broken",
    "tire flat"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_records():

    images_dir = SOURCE_DIR / "images" / "train"

    labels_dir = SOURCE_DIR / "labels" / "train"

    records = []

    for image in sorted(images_dir.iterdir()):

        if image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label = labels_dir / f"{image.stem}.txt"

        if not label.is_file():
            raise FileNotFoundError(label)

        class_ids = [
            int(line.split()[0])
            for line in label.read_text().splitlines()
            if line.strip()
        ]

        if class_ids:

            records.append({
                "image": image,
                "label": label,
                "classes": set(class_ids),
                "annotations": class_ids
            })

    random.Random(RANDOM_SEED).shuffle(records)

    return records


def select_balanced_images(records):

    selected = []

    remaining = records.copy()

    class_counts = Counter()

    if len(remaining) < TARGET_IMAGES:
        raise ValueError("Not enough training images")

    while len(selected) < TARGET_IMAGES:

        available_classes = {
            class_id
            for record in remaining
            for class_id in record["classes"]
        }

        target_class = min(
            available_classes,
            key=lambda class_id: (
                class_counts[class_id],
                class_id
            )
        )

        candidates = [
            record
            for record in remaining
            if target_class in record["classes"]
        ]

        chosen = min(
            candidates,
            key=lambda record: sum(
                class_counts[class_id]
                for class_id in record["classes"]
            )
        )

        selected.append(chosen)

        remaining.remove(chosen)

        class_counts.update(chosen["classes"])

    return selected


def save_dataset(selected):

    images_dir = OUTPUT_DIR / "images" / "train"

    labels_dir = OUTPUT_DIR / "labels" / "train"

    images_dir.mkdir(parents=True, exist_ok=True)

    labels_dir.mkdir(parents=True, exist_ok=True)

    annotation_counts = Counter()

    image_counts = Counter()

    for record in selected:

        image = record["image"]

        label = record["label"]

        shutil.copy2(image, images_dir / image.name)

        shutil.copy2(label, labels_dir / label.name)

        annotation_counts.update(
            record["annotations"]
        )

        image_counts.update(
            record["classes"]
        )

    print("\n===== CLASS DISTRIBUTION =====")

    for class_id, name in enumerate(CLASS_NAMES):

        print(
            f"{name:15} | "
            f"Images: {image_counts[class_id]:4} | "
            f"Annotations: {annotation_counts[class_id]:4}"
        )


def create_config():

    validation_dir = (
        SOURCE_DIR / "images" / "val"
    )

    config = {
        "path": OUTPUT_DIR.as_posix(),
        "train": "images/train",
        "val": validation_dir.as_posix(),
        "nc": len(CLASS_NAMES),
        "names": dict(enumerate(CLASS_NAMES))
    }

    config_path = OUTPUT_DIR / "data.yaml"

    with config_path.open("w", encoding="utf-8") as file:

        yaml.safe_dump(
            config,
            file,
            sort_keys=False
        )

    print("\nConfiguration saved at:", config_path)


def main():

    print("===== AUTOINSPECT AI =====")

    print("Preparing class-aware dataset...")

    records = load_records()

    selected = select_balanced_images(records)

    save_dataset(selected)

    create_config()

    print("\n===== FINAL REPORT =====")

    print("Training images:", len(selected))

    print("Damage categories:", len(CLASS_NAMES))

    print("Random seed:", RANDOM_SEED)

    print("Original dataset unchanged")

    print("Class-aware dataset created successfully!")


if __name__ == "__main__":
    main()