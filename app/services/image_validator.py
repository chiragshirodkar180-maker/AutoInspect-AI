
import cv2
from pathlib import Path


class ImageValidator:

    def __init__(self):

        self.allowed_formats = {
            ".jpg", ".jpeg", ".png", ".webp"
        }

        self.max_file_size = 10 * 1024 * 1024

        self.min_width = 224
        self.min_height = 224

        self.max_width = 4096
        self.max_height = 4096

    def validate_image(self, image_path):

        image_path = Path(image_path)

        # Check file existence
        if not image_path.exists():
            raise FileNotFoundError(
                "Image file does not exist."
            )

        # Check whether the path is a file
        if not image_path.is_file():
            raise ValueError(
                "The provided path is not a file."
            )

        # Check supported image format
        if image_path.suffix.lower() not in self.allowed_formats:
            raise ValueError(
                "Unsupported image format."
            )

        # Check file size
        file_size = image_path.stat().st_size

        if file_size == 0:
            raise ValueError(
                "Image file is empty."
            )

        if file_size > self.max_file_size:
            raise ValueError(
                "Image file exceeds the 10 MB limit."
            )

        # Check whether image is readable
        image = cv2.imread(str(image_path))

        if image is None or image.size == 0:
            raise ValueError(
                "Image is corrupted or unreadable."
            )

        # Extract image dimensions
        height, width = image.shape[:2]

        # Check minimum dimensions
        if width < self.min_width or height < self.min_height:
            raise ValueError(
                "Image dimensions are too small."
            )

        # Check maximum dimensions
        if width > self.max_width or height > self.max_height:
            raise ValueError(
                "Image dimensions are too large."
            )

        # Display image information
        print("Image format:", image_path.suffix.upper())
        print("Image width:", width)
        print("Image height:", height)
        print("Image channels:", image.shape[2])
        print("File size:", round(file_size / 1024, 2), "KB")

        return True


if __name__ == "__main__":

    validator = ImageValidator()

    image_path = "data/uploads/sample_car.jpg"

    try:
        validator.validate_image(image_path)
        print("Image validation successful!")

    except (OSError, ValueError, cv2.error) as error:
        print("Validation failed:", error)
