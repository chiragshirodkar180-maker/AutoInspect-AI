
import cv2
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[1]

IMAGE_PATH = (
    BASE_DIR / "data" / "uploads" / "sample_car.jpg"
)

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "predictions"
)


def test_inference():

    if not IMAGE_PATH.is_file():
        raise FileNotFoundError("Sample image not found")

    print("Loading YOLO11 Nano model...")

    model = YOLO(str(BASE_DIR / "yolo11n.pt"))

    results = model.predict(
        source=str(IMAGE_PATH),
        device="cpu",
        imgsz=320,
        conf=0.25
    )

    result = results[0]

    print("\n===== DETECTION RESULTS =====")

    print("Total detected objects:", len(result.boxes))

    for box in result.boxes:

        class_id = int(box.cls.item())
        confidence = float(box.conf.item())

        class_name = model.names[class_id]

        print("Object:", class_name)
        print(f"Confidence: {confidence * 100:.2f}%")

    annotated_image = result.plot()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "first_prediction.jpg"

    if not cv2.imwrite(str(output_path), annotated_image):
        raise IOError("Unable to save prediction")

    print("\nInference time:", result.speed["inference"], "ms")
    print("Prediction saved at:", output_path)
    print("YOLO inference completed successfully!")


if __name__ == "__main__":
    test_inference()
