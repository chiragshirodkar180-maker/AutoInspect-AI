
import torch
import ultralytics
from ultralytics import YOLO


def test_model():

    print("===== AUTOINSPECT AI - MODEL TEST =====")

    print("PyTorch Version:", torch.__version__)
    print("Ultralytics Version:", ultralytics.__version__)
    print("CUDA Available:", torch.cuda.is_available())

    print("\nLoading YOLO11 Nano model...")

    model = YOLO("yolo11n.pt")

    print("\nModel loaded successfully!")
    print("Model task:", model.task)
    print("Pretrained classes:", len(model.names))

    model.info()

    print("\nYOLO model test completed successfully!")


if __name__ == "__main__":
    test_model()

