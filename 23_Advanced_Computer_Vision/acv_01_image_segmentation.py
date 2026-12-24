import cv2
import numpy as np
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_sample_image():
    image = np.full((500, 500, 3), 230, dtype=np.uint8)

    # Draw foreground object
    cv2.circle(
        image,
        (250, 250),
        125,
        (40, 90, 210),
        -1
    )

    cv2.circle(
        image,
        (215, 210),
        25,
        (80, 140, 240),
        -1
    )

    cv2.putText(
        image,
        "Foreground",
        (170, 450),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2
    )

    return image


def main():
    print("IMAGE SEGMENTATION")
    print("-" * 40)

    image = create_sample_image()

    cv2.imwrite(
        str(OUTPUT_DIR / "segmentation_original.png"),
        image
    )

    # Initialize segmentation mask
    mask = np.zeros(
        image.shape[:2],
        dtype=np.uint8
    )

    background_model = np.zeros(
        (1, 65),
        np.float64
    )

    foreground_model = np.zeros(
        (1, 65),
        np.float64
    )

    # Define approximate foreground rectangle
    rectangle = (90, 90, 320, 320)

    # Apply GrabCut
    cv2.grabCut(
        image,
        mask,
        rectangle,
        background_model,
        foreground_model,
        5,
        cv2.GC_INIT_WITH_RECT
    )

    # Create binary foreground mask
    foreground_mask = np.where(
        (mask == cv2.GC_FGD) |
        (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    # Apply segmentation
    result = cv2.bitwise_and(
        image,
        image,
        mask=foreground_mask
    )

    # Save outputs
    cv2.imwrite(
        str(OUTPUT_DIR / "segmentation_mask.png"),
        foreground_mask
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "segmentation_result.png"),
        result
    )

    print("Original Image: Created")
    print("Foreground Mask: Generated")
    print("Image Segmentation: Completed")

    print("\nResults saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()