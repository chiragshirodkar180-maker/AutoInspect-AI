
import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


class ImageProcessor:

    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height

    def load_image(self, image_path):
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError("Unable to load image.")

        return image

    def resize_image(self, image):
        return cv2.resize(
            image,
            (self.width, self.height),
            interpolation=cv2.INTER_AREA
        )

    def convert_to_grayscale(self, image):
        return cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

    def save_image(self, image, output_path):
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        if not cv2.imwrite(str(output_path), image):
            raise IOError("Unable to save image.")

        return output_path

    def process_image(self, image_path, output_dir):
        output_dir = Path(output_dir)

        original = self.load_image(image_path)
        resized = self.resize_image(original)
        grayscale = self.convert_to_grayscale(resized)

        resized_path = self.save_image(
            resized,
            output_dir / "resized_car.jpg"
        )

        grayscale_path = self.save_image(
            grayscale,
            output_dir / "grayscale_car.jpg"
        )

        return {
            "original": original,
            "resized": resized,
            "grayscale": grayscale,
            "resized_path": resized_path,
            "grayscale_path": grayscale_path
        }


if __name__ == "__main__":

    processor = ImageProcessor()

    image_path = (
        BASE_DIR / "data" / "uploads" / "sample_car.jpg"
    )

    output_dir = BASE_DIR / "data" / "processed"

    try:
        result = processor.process_image(
            image_path, output_dir
        )

        print("AutoInspect AI - Image Preprocessing")
        print("-" * 40)

        print("Original:", result["original"].shape)
        print("Resized:", result["resized"].shape)
        print("Grayscale:", result["grayscale"].shape)

        print("Resized saved:", result["resized_path"])
        print("Grayscale saved:", result["grayscale_path"])

        print("Image preprocessing completed successfully!")

        cv2.imshow("Original Image", result["original"])
        cv2.imshow("Resized Image", result["resized"])
        cv2.imshow("Grayscale Image", result["grayscale"])

        cv2.waitKey(0)
        cv2.destroyAllWindows()

    except (ValueError, OSError, cv2.error) as error:
        print("Error:", error)
