import csv
import time
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "training"
    / "cpu_pilot"
    / "weights"
    / "best.pt"
)

DATASET_PATH = (
    ROOT_DIR
    / "data"
    / "datasets"
    / "yolo"
    / "data.yaml"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "data"
    / "processed"
    / "evaluation"
)

RESOLUTIONS = [320, 480, 640]

CLASS_NAMES = {
    0: "dent",
    1: "scratch",
    2: "crack",
    3: "glass shatter",
    4: "lamp broken",
    5: "tire flat",
}


def evaluate_resolution(resolution):

    print(
        f"\n===== EVALUATING {resolution}px ====="
    )

    model = YOLO(str(MODEL_PATH))

    start_time = time.perf_counter()

    metrics = model.val(
        data=str(DATASET_PATH),
        split="val",
        imgsz=resolution,
        batch=2,
        device="cpu",
        workers=0,
        fraction=1.0,
        conf=0.001,
        iou=0.7,
        half=False,
        augment=False,
        plots=False,
        verbose=False,
        project=str(
            OUTPUT_DIR / "resolution_experiment"
        ),
        name=f"imgsz_{resolution}",
        exist_ok=True,
    )

    evaluation_time = (
        time.perf_counter() - start_time
    )

    result = {
        "resolution": resolution,
        "precision": round(
            float(metrics.box.mp) * 100, 4
        ),
        "recall": round(
            float(metrics.box.mr) * 100, 4
        ),
        "mAP50": round(
            float(metrics.box.map50) * 100, 4
        ),
        "mAP50-95": round(
            float(metrics.box.map) * 100, 4
        ),
        "inference_ms": round(
            float(metrics.speed["inference"]), 2
        ),
        "evaluation_seconds": round(
            evaluation_time, 2
        ),
    }

    class_results = []

    evaluated_classes = {
        int(class_id)
        for class_id in metrics.box.ap_class_index
    }

    if evaluated_classes != set(CLASS_NAMES):
        raise ValueError(
            "Not all six classes were evaluated."
        )

    class_scores = metrics.box.maps

    for class_id, category in CLASS_NAMES.items():

        class_results.append({
            "resolution": resolution,
            "class_id": class_id,
            "category": category,
            "AP50-95": round(
                float(class_scores[class_id]) * 100,
                4
            ),
        })

    print("\n===== EVALUATION RESULT =====")

    print("Resolution:", resolution)

    print(
        f"Precision: {result['precision']:.2f}%"
    )

    print(
        f"Recall: {result['recall']:.2f}%"
    )

    print(
        f"mAP50: {result['mAP50']:.2f}%"
    )

    print(
        f"mAP50-95: {result['mAP50-95']:.2f}%"
    )

    print(
        f"Inference time: "
        f"{result['inference_ms']:.2f} ms/image"
    )

    print(
        f"Evaluation time: "
        f"{evaluation_time:.2f} seconds"
    )

    return result, class_results


def save_csv(records, output_path):

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)

    print("Report saved:", output_path)


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.set_num_threads(2)

    overall_results = []

    per_class_results = []

    print(
        "===== AUTOINSPECT AI - RESOLUTION EXPERIMENT ====="
    )

    print("Model:", MODEL_PATH)

    print("Device: CPU")

    print("Resolutions:", RESOLUTIONS)

    for resolution in RESOLUTIONS:

        result, class_results = (
            evaluate_resolution(resolution)
        )

        overall_results.append(result)

        per_class_results.extend(class_results)

        save_csv(
            overall_results,
            OUTPUT_DIR / "resolution_comparison.csv"
        )

        save_csv(
            per_class_results,
            OUTPUT_DIR
            / "resolution_per_class_comparison.csv"
        )

    print("\n===== FINAL RESOLUTION COMPARISON =====")

    print(
        f"{'Size':<8}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'mAP50':>10}"
        f"{'mAP50-95':>12}"
        f"{'ms/image':>12}"
    )

    for result in overall_results:

        print(
            f"{result['resolution']:<8}"
            f"{result['precision']:>11.2f}%"
            f"{result['recall']:>9.2f}%"
            f"{result['mAP50']:>9.2f}%"
            f"{result['mAP50-95']:>11.2f}%"
            f"{result['inference_ms']:>12.2f}"
        )

    best_result = max(
        overall_results,
        key=lambda result: result["mAP50-95"]
    )

    print(
        "\nBest evaluated resolution:",
        best_result["resolution"]
    )

    print(
        "Best validation mAP50-95:",
        f"{best_result['mAP50-95']:.2f}%"
    )

    print(
        "\nResolution evaluation completed successfully!"
    )


if __name__ == "__main__":
    main()