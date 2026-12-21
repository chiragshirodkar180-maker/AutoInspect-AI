from pathlib import Path
import random
import shutil
import yaml
from collections import Counter


BASE_DIR = Path(__file__).resolve().parents[1]

SOURCE_DIR = BASE_DIR / "data" / "datasets" / "yolo"

OUTPUT_DIR = BASE_DIR / "data" / "datasets" / "yolo_smoke"

CLASS_NAMES = [
    "dent",
    "scratch",
    "crack",
    "glass shatter",
    "lamp broken",
    "tire flat"
]

RANDOM_SEED = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def create_subset(split, sample_size):

    source_images = SOURCE_DIR / "images" / split
    source_labels = SOURCE_DIR / "labels" / split

    output_images = OUTPUT_DIR / "images" / split
    output_labels = OUTPUT_DIR / "labels" / split

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    records = []

    for image in sorted(source_images.iterdir()):

        if image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label = source_labels / f"{image.stem}.txt"

        if not label.is_file():
            raise FileNotFoundError(label)

        class_ids = [
            int(line.split()[0])
            for line in label.read_text().splitlines()
            if line.strip()
        ]

        records.append((image, label, class_ids))

    if len(records) < sample_size:
        raise ValueError("Not enough images in dataset")

    random.Random(RANDOM_SEED).shuffle(records)

    selected = {}

    # Ensure every damage category is represented.
    for class_id in range(len(CLASS_NAMES)):

        for record in records:

            if class_id in record[2]:
                selected[record[0]] = record
                break

        else:
            raise ValueError(
                f"Class {class_id} missing from {split}"
            )

    # Fill the remaining positions.
    for record in records:

        if len(selected) >= sample_size:
            break

        selected[record[0]] = record

    class_counts = Counter()

    for image, label, class_ids in selected.values():

        shutil.copy2(image, output_images / image.name)
        shutil.copy2(label, output_labels / label.name)

        class_counts.update(class_ids)

    print(f"\n{split.upper()} DATASET")
    print("Images copied:", len(selected))
    print("Labels copied:", len(selected))

    print("\nDamage distribution:")

    for class_id, name in enumerate(CLASS_NAMES):
        print(f"{name}: {class_counts[class_id]}")


def create_config():

    config = {
        "path": OUTPUT_DIR.as_posix(),
        "train": "images/train",
        "val": "images/val",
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

    print("\nConfiguration saved at:")
    print(config_path)


def main():

    print("===== AUTOINSPECT AI =====")
    print("Preparing smoke test dataset...")

    create_subset("train", 64)
    create_subset("val", 16)

    create_config()

    print("\n===== FINAL REPORT =====")
    print("Training images: 64")
    print("Validation images: 16")
    print("Total images: 80")
    print("Damage categories: 6")
    print("Smoke test dataset created successfully!")


if __name__ == "__main__":
    main()