from pathlib import Path
import csv
import torch
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_CONFIG = (
    BASE_DIR / "data" / "datasets" / "yolo" / "data.yaml"
)

TRAINING_DIR = (
    BASE_DIR / "data" / "processed" / "training"
)

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "evaluation"
)

MODELS = {
    "Day 10": (
        TRAINING_DIR / "day10_smoke" / "weights" / "best.pt"
    ),
    "Day 11": (
        TRAINING_DIR / "cpu_pilot" / "weights" / "best.pt"
    )
}


def evaluate_model(name, model_path):

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    print(f"\nEvaluating {name} model...")

    model = YOLO(str(model_path))

    metrics = model.val(
        data=str(DATA_CONFIG),
        split="val",
        imgsz=320,
        batch=2,
        device="cpu",
        workers=0,
        fraction=1.0,
        conf=0.001,
        iou=0.7,
        half=False,
        augment=False,
        plots=False,
        project=str(OUTPUT_DIR),
        name=name.replace(" ", "_").lower(),
        exist_ok=False
    )

    return {
        "Model": name,
        "Precision": round(float(metrics.box.mp) * 100, 4),
        "Recall": round(float(metrics.box.mr) * 100, 4),
        "mAP50": round(float(metrics.box.map50) * 100, 4),
        "mAP50-95": round(float(metrics.box.map) * 100, 4)
    }


def main():

    torch.set_num_threads(2)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for name, model_path in MODELS.items():

        result = evaluate_model(name, model_path)

        results.append(result)

    print("\n===== MODEL COMPARISON =====")

    for result in results:

        print("\nModel:", result["Model"])

        for key, value in result.items():

            if key != "Model":
                print(f"{key}: {value:.2f}%")

    report_path = OUTPUT_DIR / "model_comparison.csv"

    with report_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Model",
                "Precision",
                "Recall",
                "mAP50",
                "mAP50-95"
            ]
        )

        writer.writeheader()

        writer.writerows(results)

    print("\nReport saved at:", report_path)

    print("Model comparison completed successfully!")


if __name__ == "__main__":
    main()