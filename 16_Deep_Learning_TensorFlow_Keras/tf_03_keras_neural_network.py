
import tensorflow as tf
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main():
    tf.keras.utils.set_random_seed(42)

    # Generate dataset
    X, y = make_moons(
        n_samples=1000,
        noise=0.20,
        random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Build neural network
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # Train model
    history = model.fit(
        X_train,
        y_train,
        epochs=30,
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

    print("Training Accuracy:",
          round(history.history["accuracy"][-1], 4))

    print("Validation Accuracy:",
          round(history.history["val_accuracy"][-1], 4))

    print("Testing Accuracy:", round(accuracy, 4))
    print("Testing Loss:", round(loss, 4))


if __name__ == "__main__":
    main()
