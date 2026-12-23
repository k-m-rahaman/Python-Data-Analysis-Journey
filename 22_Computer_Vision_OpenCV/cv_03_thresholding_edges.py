import cv2
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"


def main():
    print("THRESHOLDING AND EDGE DETECTION")
    print("-" * 45)

    image_path = OUTPUT_DIR / "sample_image.png"

    image = cv2.imread(str(image_path))

    if image is None:
        print("Sample image not found.")
        print("Run cv_01_image_basics.py first.")
        return

    # Convert to grayscale
    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    # Reduce image noise
    blurred = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    # Binary thresholding
    _, binary = cv2.threshold(
        blurred,
        180,
        255,
        cv2.THRESH_BINARY
    )

    # Adaptive thresholding
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    # Canny edge detection
    edges = cv2.Canny(
        blurred, 50, 150
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "binary_threshold.png"),
        binary
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "adaptive_threshold.png"),
        adaptive
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "canny_edges.png"),
        edges
    )

    print("Binary Thresholding: Completed")
    print("Adaptive Thresholding: Completed")
    print("Canny Edge Detection: Completed")

    print("\nOutput images saved successfully.")


if __name__ == "__main__":
    main()