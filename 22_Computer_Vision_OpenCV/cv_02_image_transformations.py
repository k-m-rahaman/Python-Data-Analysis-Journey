import cv2
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"


def main():
    print("IMAGE TRANSFORMATIONS")
    print("-" * 40)

    image_path = OUTPUT_DIR / "sample_image.png"

    image = cv2.imread(str(image_path))

    if image is None:
        print("Sample image not found.")
        print("Run cv_01_image_basics.py first.")
        return

    # Resize image
    resized = cv2.resize(image, (320, 240))

    # Flip horizontally
    horizontal_flip = cv2.flip(image, 1)

    # Flip vertically
    vertical_flip = cv2.flip(image, 0)

    # Rotate 90 degrees clockwise
    rotated = cv2.rotate(
        image, cv2.ROTATE_90_CLOCKWISE
    )

    # Crop a selected region
    cropped = image[50:250, 100:400]

    # Save results
    cv2.imwrite(
        str(OUTPUT_DIR / "resized.png"), resized
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "horizontal_flip.png"),
        horizontal_flip
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "vertical_flip.png"),
        vertical_flip
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "rotated.png"), rotated
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "cropped.png"), cropped
    )

    print("Original Shape:", image.shape)
    print("Resized Shape:", resized.shape)
    print("Horizontal Flip: Completed")
    print("Vertical Flip: Completed")
    print("Rotation: Completed")
    print("Cropping: Completed")

    print("\nAll transformed images saved successfully.")


if __name__ == "__main__":
    main()