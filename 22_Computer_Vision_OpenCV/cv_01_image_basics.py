import cv2
import numpy as np
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_sample_image():
    image = np.full((480, 640, 3), 245, dtype=np.uint8)

    # Draw a blue rectangle
    cv2.rectangle(
        image, (50, 60), (250, 200), (255, 0, 0), -1
    )

    # Draw a green circle
    cv2.circle(
        image, (430, 130), 70, (0, 180, 0), -1
    )

    # Draw a red line
    cv2.line(
        image, (50, 300), (590, 300), (0, 0, 255), 5
    )

    # Add text
    cv2.putText(
        image,
        "OpenCV Basics",
        (160, 400),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 0, 0),
        2
    )

    return image


def main():
    print("OPENCV IMAGE BASICS")
    print("-" * 40)

    image_path = OUTPUT_DIR / "sample_image.png"

    sample_image = create_sample_image()
    cv2.imwrite(str(image_path), sample_image)

    image = cv2.imread(str(image_path))

    if image is None:
        print("Error: Could not load image.")
        return

    height, width, channels = image.shape

    print("Image Loaded Successfully")
    print("Height:", height)
    print("Width:", width)
    print("Channels:", channels)
    print("Data Type:", image.dtype)

    # Convert BGR image to grayscale
    gray_image = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    # Split colour channels
    blue, green, red = cv2.split(image)

    cv2.imwrite(
        str(OUTPUT_DIR / "grayscale.png"), gray_image
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "blue_channel.png"), blue
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "green_channel.png"), green
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "red_channel.png"), red
    )

    print("\nImages saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()