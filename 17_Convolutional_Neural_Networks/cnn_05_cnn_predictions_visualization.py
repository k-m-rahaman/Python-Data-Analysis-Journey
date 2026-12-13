import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def main():
    tf.keras.utils.set_random_seed(42)

    # Load dataset
    digits = load_digits()

    X = digits.images.astype("float32") / 16.0
    y = digits.target

    X = X[..., np.newaxis]
    X = tf.image.resize(X, (28, 28)).numpy()

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Build CNN
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(
            16, 3, activation="relu", padding="same"
        ),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(
            32, 3, activation="relu", padding="same"
        ),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Train model
    model.fit(
        X_train,
        y_train,
        epochs=12,
        batch_size=32,
        verbose=0
    )

    # Predict first 10 test images
    predictions = model.predict(
        X_test[:10],
        verbose=0
    )

    predicted_digits = np.argmax(
        predictions, axis=1
    )

    print("Actual Digits:")
    print(y_test[:10])

    print("\nPredicted Digits:")
    print(predicted_digits)

    # Visualize predictions
    fig, axes = plt.subplots(
        2, 5, figsize=(12, 5)
    )

    for i, ax in enumerate(axes.flat):
        ax.imshow(
            X_test[i].squeeze(),
            cmap="gray"
        )

        ax.set_title(
            f"Actual: {y_test[i]}\n"
            f"Predicted: {predicted_digits[i]}"
        )

        ax.axis("off")

    plt.suptitle("CNN Handwritten Digit Predictions")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()