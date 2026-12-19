
import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

YOLO_DIR = BASE_DIR / "data" / "datasets" / "yolo"

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "visualizations"
)

CLASS_NAMES = {
    0: "Dent",
    1: "Scratch",
    2: "Crack",
    3: "Glass shatter",
    4: "Lamp broken",
    5: "Tire flat"
}

CLASS_COLORS = {
    0: (0, 255, 0),
    1: (0, 0, 255),
    2: (255, 0, 0),
    3: (0, 255, 255),
    4: (255, 0, 255),
    5: (0, 165, 255)
}


def visualize_image(split, image_name, show=True):

    image_dir = YOLO_DIR / "images" / split
    label_dir = YOLO_DIR / "labels" / split

    image_path = next(
        image_dir.glob(f"{image_name}.*"), None
    )

    if image_path is None:
        raise FileNotFoundError("Image not found")

    label_path = label_dir / f"{image_name}.txt"

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read image")

    height, width = image.shape[:2]

    print("Image:", image_path.name)
    print("Width:", width)
    print("Height:", height)

    annotations = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    count = 0

    for line in annotations:

        if not line.strip():
            continue

        class_id, xc, yc, w, h = map(
            float, line.split()
        )

        class_id = int(class_id)

        x1 = max(0, round((xc - w / 2) * width))
        y1 = max(0, round((yc - h / 2) * height))

        x2 = min(width - 1, round((xc + w / 2) * width))
        y2 = min(height - 1, round((yc + h / 2) * height))

        name = CLASS_NAMES[class_id]
        color = CLASS_COLORS[class_id]

        cv2.rectangle(
            image, (x1, y1), (x2, y2), color, 2
        )

        cv2.putText(
            image,
            name,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        print("Damage annotation:", name)

        count += 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        OUTPUT_DIR / f"{split}_{image_name}_annotated.jpg"
    )

    if not cv2.imwrite(str(output_path), image):
        raise IOError("Unable to save annotated image")

    print("Total annotations:", count)
    print("Saved at:", output_path)

    if show:
        scale = min(900 / width, 650 / height, 1.0)

        preview = cv2.resize(
            image,
            (int(width * scale), int(height * scale))
        )

        cv2.imshow(
            "AutoInspect AI - Damage Annotations",
            preview
        )

        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    visualize_image("train", "000001")
