import tensorflow as tf
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def main():
    tf.keras.utils.set_random_seed(42)

    # Load dataset
    digits = load_digits()

    X = digits.images.astype("float32") / 16.0
    y = digits.target

    # Add channel dimension
    X = X[..., np.newaxis]

    # Resize images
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

    # Compile model
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Train CNN
    model.fit(
        X_train,
        y_train,
        epochs=12,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )

    # Evaluate model
    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    print("CNN Test Accuracy:", round(accuracy, 4))
    print("CNN Test Loss:", round(loss, 4))


if __name__ == "__main__":
    main()