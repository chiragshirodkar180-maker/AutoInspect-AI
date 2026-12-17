
import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


class ImageEnhancer:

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

    def reduce_noise(self, image):
        return cv2.GaussianBlur(image, (5, 5), 0)

    def convert_to_grayscale(self, image):
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def detect_edges(self, image):
        return cv2.Canny(image, 50, 150)

    def enhance_contrast(self, image):
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        return clahe.apply(image)

    def adjust_brightness_contrast(
        self, image, alpha=1.2, beta=20
    ):
        return cv2.convertScaleAbs(
            image, alpha=alpha, beta=beta
        )

    def save_image(self, image, output_path):
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        if not cv2.imwrite(str(output_path), image):
            raise IOError(
                f"Unable to save: {output_path}"
            )

        return output_path

    def enhance_image(self, image_path, output_dir):

        output_dir = Path(output_dir)

        original = self.load_image(image_path)
        resized = self.resize_image(original)
        blurred = self.reduce_noise(resized)
        gray = self.convert_to_grayscale(blurred)
        edges = self.detect_edges(gray)
        enhanced = self.enhance_contrast(gray)

        adjusted = self.adjust_brightness_contrast(
            resized
        )

        results = {
            "resized": resized,
            "blurred": blurred,
            "grayscale": gray,
            "edges": edges,
            "clahe": enhanced,
            "brightness_contrast": adjusted
        }

        for name, image in results.items():

            output_path = output_dir / f"{name}_car.png"

            self.save_image(image, output_path)

            print(f"Saved: {output_path.name}")

        return results


if __name__ == "__main__":

    enhancer = ImageEnhancer()

    image_path = (
        BASE_DIR / "data" / "uploads" / "sample_car.jpg"
    )

    output_dir = (
        BASE_DIR / "data" / "processed" / "enhanced"
    )

    try:

        print("AutoInspect AI - Advanced Image Processing")
        print("-" * 45)

        results = enhancer.enhance_image(
            image_path, output_dir
        )

        print("-" * 45)
        print("Image enhancement completed successfully!")
        print("Total processed images:", len(results))
        print("Output folder:", output_dir)

        for name, image in results.items():
            cv2.imshow(name, image)

        cv2.waitKey(0)
        cv2.destroyAllWindows()

    except (ValueError, OSError, cv2.error) as error:
        print("Error:", error)
