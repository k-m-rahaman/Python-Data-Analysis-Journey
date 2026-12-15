import tensorflow as tf
import numpy as np

from sklearn.model_selection import train_test_split


def main():
    tf.keras.utils.set_random_seed(42)

    rng = np.random.default_rng(42)

    # Generate binary sequences
    X = rng.integers(
        0, 2,
        size=(5000, 20, 1)
    ).astype("float32")

    # Label 1 if more than half the values are 1
    y = (
        X.sum(axis=(1, 2)) > 10
    ).astype("float32")

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Build Bidirectional LSTM
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(20, 1)),

        tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(32)
        ),

        tf.keras.layers.Dense(16, activation="relu"),

        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # Train model
    model.fit(
        X_train,
        y_train,
        epochs=8,
        batch_size=64,
        validation_split=0.2,
        verbose=0
    )

    # Evaluate model
    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    print("Bidirectional LSTM Accuracy:",
          round(accuracy, 4))

    # Make predictions
    predictions = model.predict(
        X_test[:5],
        verbose=0
    )

    predicted_labels = (
        predictions.flatten() >= 0.5
    ).astype(int)

    print("\nActual Labels:")
    print(y_test[:5].astype(int))

    print("\nPredicted Labels:")
    print(predicted_labels)


if __name__ == "__main__":
    main()