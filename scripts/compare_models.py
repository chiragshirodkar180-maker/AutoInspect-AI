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
        TRAINING_DIR / "day10_smoke"
        / "weights" / "best.pt"
    ),

    "Day 11": (
        TRAINING_DIR / "cpu_pilot"
        / "weights" / "best.pt"
    ),

    "Day 12": (
        TRAINING_DIR / "balanced_cpu"
        / "weights" / "best.pt"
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

    overall = {
        "Model": name,
        "Precision": round(float(metrics.box.mp) * 100, 4),
        "Recall": round(float(metrics.box.mr) * 100, 4),
        "mAP50": round(float(metrics.box.map50) * 100, 4),
        "mAP50-95": round(float(metrics.box.map) * 100, 4)
    }

    per_class = []

    for class_id, class_name in model.names.items():

        score = float(metrics.box.maps[class_id]) * 100

        per_class.append({
            "Model": name,
            "Category": class_name,
            "mAP50-95": round(score, 4)
        })

    return overall, per_class


def save_report(path, records):

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys()
        )

        writer.writeheader()

        writer.writerows(records)


def main():

    torch.set_num_threads(2)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    overall_results = []

    class_results = []

    for name, model_path in MODELS.items():

        overall, per_class = evaluate_model(
            name,
            model_path
        )

        overall_results.append(overall)

        class_results.extend(per_class)

    print("\n===== OVERALL MODEL COMPARISON =====")

    for result in overall_results:

        print("\nModel:", result["Model"])

        for key, value in result.items():

            if key != "Model":

                print(f"{key}: {value:.2f}%")

    print("\n===== PER-CLASS COMPARISON =====")

    for result in class_results:

        print(
            f'{result["Model"]} | '
            f'{result["Category"]} | '
            f'mAP50-95: {result["mAP50-95"]:.2f}%'
        )

    overall_path = (
        OUTPUT_DIR / "model_comparison.csv"
    )

    class_path = (
        OUTPUT_DIR / "per_class_comparison.csv"
    )

    save_report(overall_path, overall_results)

    save_report(class_path, class_results)

    print("\nOverall report:", overall_path)

    print("Per-class report:", class_path)

    print("\nModel comparison completed successfully!")


if __name__ == "__main__":
    main()