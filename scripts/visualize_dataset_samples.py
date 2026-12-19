
from visualize_annotations import (
    visualize_image,
    YOLO_DIR,
    CLASS_NAMES
)


def visualize_samples():

    total_samples = 0

    for split in ["train", "val", "test"]:

        print(f"\nProcessing {split.upper()} dataset")

        label_dir = YOLO_DIR / "labels" / split

        selected = {}

        for label_path in sorted(label_dir.glob("*.txt")):

            lines = label_path.read_text(
                encoding="utf-8"
            ).splitlines()

            for line in lines:
                if not line.strip():
                    continue

                class_id = int(line.split()[0])

                if class_id not in selected:
                    selected[class_id] = label_path.stem

            if len(selected) == len(CLASS_NAMES):
                break

        image_names = sorted(set(selected.values()))

        for image_name in image_names:
            visualize_image(
                split, image_name, show=False
            )
            total_samples += 1

        print("\nSelected damage categories:")

        for class_id, image_name in selected.items():
            print(CLASS_NAMES[class_id], ":", image_name)

        print("Sample images generated:", len(image_names))

    print("\n===== VISUALIZATION REPORT =====")
    print("Total sample images:", total_samples)
    print("Sample visualization completed successfully!")


if __name__ == "__main__":
    visualize_samples()
