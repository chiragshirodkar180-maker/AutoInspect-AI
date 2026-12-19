
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

YOLO_DIR = BASE_DIR / "data" / "datasets" / "yolo"

yaml_content = f"""path: "{YOLO_DIR.as_posix()}"

train: images/train
val: images/val
test: images/test

nc: 6

names:
  0: dent
  1: scratch
  2: crack
  3: glass shatter
  4: lamp broken
  5: tire flat
"""

yaml_path = YOLO_DIR / "data.yaml"

yaml_path.write_text(yaml_content, encoding="utf-8")

print("Dataset configuration created successfully!")
print("Saved at:", yaml_path)
print("\nConfiguration:")
print(yaml_content)
