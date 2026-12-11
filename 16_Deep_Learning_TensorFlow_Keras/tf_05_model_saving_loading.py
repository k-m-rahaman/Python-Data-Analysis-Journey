
import tensorflow as tf
import numpy as np
from pathlib import Path
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def main():
    tf.keras.utils.set_random_seed(42)

    # Load dataset
    digits = load_digits()

    X = digits.data.astype("float32") / 16.0
    y = digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Build model
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(64,)),
        tf.keras.layers.Dense(128, activation="relu"),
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
        epochs=10,
        batch_size=32,
        verbose=0
    )

    # Save model
    model_path = (
        Path(__file__).resolve().parent /
        "digit_classifier.keras"
    )

    model.save(str(model_path))

    print("Model saved successfully!")
    print("Saved at:", model_path)

    # Load saved model
    loaded_model = tf.keras.models.load_model(
        str(model_path)
    )

    print("\nModel loaded successfully!")

    # Evaluate loaded model
    loss, accuracy = loaded_model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    print("Loaded Model Accuracy:", round(accuracy, 4))

    # Make predictions
    predictions = loaded_model.predict(
        X_test[:5],
        verbose=0
    )

    predicted_digits = np.argmax(predictions, axis=1)

    print("\nActual Digits:", y_test[:5])
    print("Predicted Digits:", predicted_digits)


if __name__ == "__main__":
    main()
