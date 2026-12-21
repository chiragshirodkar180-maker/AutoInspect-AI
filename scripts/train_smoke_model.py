from pathlib import Path
import time
import torch
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "yolo11n.pt"

DATA_CONFIG = (
    BASE_DIR / "data" / "datasets"
    / "yolo_smoke" / "data.yaml"
)

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "training"
)


def train_model():

    print("===== AUTOINSPECT AI =====")
    print("Starting custom YOLO training...")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    if not DATA_CONFIG.is_file():
        raise FileNotFoundError(DATA_CONFIG)

    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Training device: CPU")

    torch.set_num_threads(2)

    model = YOLO(str(MODEL_PATH))

    start_time = time.perf_counter()

    model.train(
        data=str(DATA_CONFIG),
        epochs=1,
        imgsz=320,
        batch=2,
        device="cpu",
        workers=0,
        cache=False,
        amp=False,
        mosaic=0.0,
        pretrained=True,
        seed=42,
        project=str(OUTPUT_DIR),
        name="day10_smoke",
        exist_ok=False,
        save=True,
        plots=True,
        val=True
    )

    elapsed_time = time.perf_counter() - start_time

    save_dir = Path(model.trainer.save_dir)

    best_model = save_dir / "weights" / "best.pt"
    last_model = save_dir / "weights" / "last.pt"

    print("\n===== TRAINING REPORT =====")
    print("Training completed successfully!")
    print("Training time:", round(elapsed_time, 2), "seconds")

    print("Best model:", best_model)
    print("Best model available:", best_model.is_file())

    print("Last model:", last_model)
    print("Last model available:", last_model.is_file())

    print("Results directory:", save_dir)


if __name__ == "__main__":
    train_model()