import cv2
import numpy as np
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_sample_image():
    image = np.full(
        (400, 500, 3),
        230,
        dtype=np.uint8
    )

    cv2.rectangle(
        image,
        (70, 70),
        (250, 280),
        (255, 0, 0),
        -1
    )

    cv2.circle(
        image,
        (360, 180),
        85,
        (0, 180, 0),
        -1
    )

    cv2.putText(
        image,
        "Image Augmentation",
        (80, 350),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2
    )

    return image


def main():
    print("IMAGE AUGMENTATION")
    print("-" * 40)

    image = create_sample_image()

    height, width = image.shape[:2]

    # 1. Horizontal flip
    flipped = cv2.flip(image, 1)

    # 2. Rotation
    matrix = cv2.getRotationMatrix2D(
        (width // 2, height // 2),
        30,
        1.0
    )

    rotated = cv2.warpAffine(
        image,
        matrix,
        (width, height)
    )

    # 3. Brightness adjustment
    bright = cv2.convertScaleAbs(
        image,
        alpha=1.0,
        beta=50
    )

    # 4. Contrast adjustment
    contrast = cv2.convertScaleAbs(
        image,
        alpha=1.5,
        beta=0
    )

    # 5. Gaussian blur
    blurred = cv2.GaussianBlur(
        image,
        (9, 9),
        0
    )

    # 6. Add random noise
    rng = np.random.default_rng(42)

    noise = rng.normal(
        0,
        15,
        image.shape
    ).astype(np.int16)

    noisy = np.clip(
        image.astype(np.int16) + noise,
        0,
        255
    ).astype(np.uint8)

    # Save images
    images = {
        "original": image,
        "flipped": flipped,
        "rotated": rotated,
        "bright": bright,
        "contrast": contrast,
        "blurred": blurred,
        "noisy": noisy
    }

    for name, augmented_image in images.items():
        output_path = OUTPUT_DIR / f"aug_{name}.png"

        cv2.imwrite(
            str(output_path),
            augmented_image
        )

        print(f"Saved: {output_path.name}")

    print("\nImage augmentation completed.")


if __name__ == "__main__":
    main()