import tensorflow as tf
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def main():
    # Load handwritten digit dataset
    digits = load_digits()

    images = digits.images.astype("float32")
    labels = digits.target

    print("Original Image Shape:", images[0].shape)

    # Normalize pixel values between 0 and 1
    images = images / 16.0

    # Add channel dimension
    images = images[..., np.newaxis]

    # Resize images from 8x8 to 28x28
    resized_images = tf.image.resize(
        images, (28, 28)
    ).numpy()

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        resized_images,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    print("\nResized Image Shape:", resized_images.shape)
    print("Training Images:", X_train.shape)
    print("Testing Images:", X_test.shape)
    print("Labels Shape:", y_train.shape)


if __name__ == "__main__":
    main()