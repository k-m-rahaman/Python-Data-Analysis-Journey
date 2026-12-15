import tensorflow as tf
import numpy as np


def create_sequences(data, sequence_length):
    X, y = [], []

    for i in range(len(data) - sequence_length):
        X.append(data[i:i + sequence_length])
        y.append(data[i + sequence_length])

    return np.array(X), np.array(y)


def main():
    tf.keras.utils.set_random_seed(42)

    # Generate time-series data
    rng = np.random.default_rng(42)

    time = np.arange(1000)

    data = (
        np.sin(0.02 * time)
        + rng.normal(0, 0.05, len(time))
    )

    # Prepare sequences
    X, y = create_sequences(data, 20)

    X = X[..., np.newaxis]

    # Split dataset
    split_index = int(len(X) * 0.8)

    X_train = X[:split_index]
    X_test = X[split_index:]

    y_train = y[:split_index]
    y_test = y[split_index:]

    # Build LSTM model
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(20, 1)),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(1)
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    # Train model
    model.fit(
        X_train,
        y_train,
        epochs=15,
        batch_size=32,
        verbose=0
    )

    # Evaluate model
    loss, mae = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    print("LSTM Test Loss:", round(loss, 4))
    print("LSTM Test MAE:", round(mae, 4))

    # Predict future value
    prediction = model.predict(
        X_test[:5],
        verbose=0
    )

    print("\nActual Values:")
    print(np.round(y_test[:5], 3))

    print("\nPredicted Values:")
    print(np.round(prediction.flatten(), 3))


if __name__ == "__main__":
    main()