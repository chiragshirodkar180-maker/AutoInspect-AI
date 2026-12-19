
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
import math

BASE_DIR = Path(__file__).resolve().parents[1]

VIS_DIR = (
    BASE_DIR / "data" / "processed" / "visualizations"
)


def create_summary():

    images = sorted(VIS_DIR.glob("*_annotated.jpg"))

    if not images:
        raise FileNotFoundError(
            "No annotated images found"
        )

    columns = 3
    rows = math.ceil(len(images) / columns)

    cell_width = 440
    cell_height = 330
    header_height = 90

    canvas = Image.new(
        "RGB",
        (
            columns * cell_width,
            header_height + rows * cell_height
        ),
        "#101827"
    )

    draw = ImageDraw.Draw(canvas)

    try:
        title_font = ImageFont.truetype("arial.ttf", 32)
        label_font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        title_font = ImageFont.load_default()
        label_font = ImageFont.load_default()

    draw.text(
        (20, 15),
        "AutoInspect AI - Day 8",
        font=title_font,
        fill="#ffffff"
    )

    draw.text(
        (20, 58),
        "CarDD Dataset - Annotation Samples",
        font=label_font,
        fill="#38bdf8"
    )

    for index, image_path in enumerate(images):

        row = index // columns
        column = index % columns

        x = column * cell_width
        y = header_height + row * cell_height

        with Image.open(image_path) as image:

            thumbnail = ImageOps.contain(
                image.convert("RGB"),
                (420, 280)
            )

            image_x = x + (cell_width - thumbnail.width) // 2
            image_y = y + (280 - thumbnail.height) // 2

            canvas.paste(
                thumbnail,
                (image_x, image_y)
            )

        draw.text(
            (x + 10, y + 290),
            image_path.stem,
            font=label_font,
            fill="white"
        )

    output_path = VIS_DIR / "annotation_summary.png"

    canvas.save(output_path)

    print("Total images included:", len(images))
    print("Annotation summary created successfully!")
    print("Saved at:", output_path)


if __name__ == "__main__":
    create_summary()
