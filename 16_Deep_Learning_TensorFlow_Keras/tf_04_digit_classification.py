
import tensorflow as tf
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def main():
    tf.keras.utils.set_random_seed(42)

    # Load digit dataset
    digits = load_digits()

    X = digits.data.astype("float32") / 16.0
    y = digits.target

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create neural network
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(64,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax")
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Train model
    model.fit(
        X_train,
        y_train,
        epochs=20,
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

    print("Test Accuracy:", round(accuracy, 4))

    # Predict digits
    predictions = model.predict(X_test[:10], verbose=0)
    predicted_digits = np.argmax(predictions, axis=1)

    print("\nActual Digits:")
    print(y_test[:10])

    print("\nPredicted Digits:")
    print(predicted_digits)


if __name__ == "__main__":
    main()
