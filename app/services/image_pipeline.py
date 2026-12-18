
import cv2
from pathlib import Path
from uuid import uuid4

from app.services.image_validator import ImageValidator
from app.services.image_processor import ImageProcessor
from app.services.image_enhancer import ImageEnhancer


BASE_DIR = Path(__file__).resolve().parents[2]


class ImagePipeline:

    def __init__(self):

        self.validator = ImageValidator()
        self.processor = ImageProcessor()
        self.enhancer = ImageEnhancer()

    def run_pipeline(self, image_path):

        image_path = Path(image_path)

        print("=" * 45)
        print("AutoInspect AI - Image Pipeline")
        print("=" * 45)

        # Stage 1: Image validation
        print("\nStage 1: Image Validation")

        self.validator.validate_image(image_path)

        print("Validation completed!")

        # Create a unique output directory
        run_id = uuid4().hex[:12]

        output_dir = (
            BASE_DIR / "data" / "processed"
            / "pipeline" / run_id
        )

        basic_dir = output_dir / "basic"
        enhanced_dir = output_dir / "enhanced"

        basic_dir.mkdir(parents=True, exist_ok=True)

        # Stage 2: Basic image processing
        print("\nStage 2: Basic Image Processing")

        image = self.processor.load_image(image_path)

        resized = self.processor.resize_image(image)

        gray = self.processor.convert_to_grayscale(
            resized
        )

        self.processor.save_image(
            resized, basic_dir / "resized.png"
        )

        self.processor.save_image(
            gray, basic_dir / "grayscale.png"
        )

        print("Basic processing completed!")

        # Stage 3: Advanced image enhancement
        print("\nStage 3: Advanced Image Enhancement")

        results = self.enhancer.enhance_image(
            image_path, enhanced_dir
        )

        print("Advanced enhancement completed!")

        # Stage 4: Final summary
        print("\nStage 4: Pipeline Summary")

        print("Basic images:", 2)
        print("Enhanced images:", len(results))
        print("Total output images:", 2 + len(results))
        print("Output directory:", output_dir)

        print("=" * 45)
        print("Pipeline completed successfully!")
        print("=" * 45)

        return output_dir


if __name__ == "__main__":

    pipeline = ImagePipeline()

    image_path = (
        BASE_DIR / "data" / "uploads" / "sample_car.jpg"
    )

    try:
        pipeline.run_pipeline(image_path)

    except (OSError, ValueError, cv2.error) as error:
        print("Pipeline failed:", error)
