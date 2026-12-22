from pathlib import Path
import argparse
import time
import yaml
import torch
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parents[1]

CONFIG_PATH = BASE_DIR / "configs" / "training.yaml"


def load_config():

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(CONFIG_PATH)

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def train_model(profile_name, dry_run=False):

    config = load_config()

    if profile_name not in config["profiles"]:
        raise ValueError(f"Invalid profile: {profile_name}")

    profile = config["profiles"][profile_name].copy()

    dataset_file = profile.pop(
        "dataset",
        config["dataset"]
    )

    settings = config["common"].copy()

    settings.update(profile)

    model_path = BASE_DIR / config["model"]

    dataset_path = BASE_DIR / dataset_file

    output_dir = BASE_DIR / config["output_directory"]

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    if not dataset_path.is_file():
        raise FileNotFoundError(dataset_path)

    device = settings["device"]

    print("\n===== AUTOINSPECT AI =====")

    print("Training profile:", profile_name)

    print("Model:", model_path)

    print("Dataset:", dataset_path)

    print("PyTorch version:", torch.__version__)

    print("CUDA available:", torch.cuda.is_available())

    print("\n===== TRAINING CONFIGURATION =====")

    for key, value in settings.items():
        print(f"{key}: {value}")

    if dry_run:

        print("\nConfiguration loaded successfully!")

        print("Model file found successfully!")

        print("Dataset configuration found!")

        print("Dry run completed successfully!")

        print("No training was performed.")

        return

    if device == "cpu":

        torch.set_num_threads(2)

        print("\nUsing CPU for training.")

    else:

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA unavailable. Select a CPU profile."
            )

        print(
            "\nUsing GPU:",
            torch.cuda.get_device_name(0)
        )

    model = YOLO(str(model_path))

    start_time = time.perf_counter()

    model.train(
        data=str(dataset_path),
        project=str(output_dir),
        **settings
    )

    elapsed_time = time.perf_counter() - start_time

    save_dir = Path(model.trainer.save_dir)

    best_model = save_dir / "weights" / "best.pt"

    last_model = save_dir / "weights" / "last.pt"

    print("\n===== FINAL TRAINING REPORT =====")

    print("Training profile:", profile_name)

    print(
        "Training time:",
        round(elapsed_time, 2),
        "seconds"
    )

    print("Best model:", best_model)

    print("Best model available:", best_model.is_file())

    print("Last model:", last_model)

    print("Last model available:", last_model.is_file())

    print("Results directory:", save_dir)

    print("Training completed successfully!")


def main():

    config = load_config()

    parser = argparse.ArgumentParser(
        description="AutoInspect AI Model Training"
    )

    parser.add_argument(
        "--profile",
        choices=list(config["profiles"].keys()),
        default="cpu_pilot",
        help="Select the training profile"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check configuration without training"
    )

    args = parser.parse_args()

    train_model(args.profile, args.dry_run)


if __name__ == "__main__":
    main()