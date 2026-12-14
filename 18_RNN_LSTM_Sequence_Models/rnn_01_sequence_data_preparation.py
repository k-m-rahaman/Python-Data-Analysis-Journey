import numpy as np


def create_sequences(data, sequence_length):
    X = []
    y = []

    for i in range(len(data) - sequence_length):
        X.append(data[i:i + sequence_length])
        y.append(data[i + sequence_length])

    return np.array(X), np.array(y)


def main():
    # Generate sample time-series data
    rng = np.random.default_rng(42)

    time = np.arange(1000)

    data = (
        np.sin(0.02 * time)
        + rng.normal(0, 0.05, len(time))
    )

    # Create sequences
    sequence_length = 20

    X, y = create_sequences(data, sequence_length)

    # Add feature dimension
    X = X[..., np.newaxis]

    # Split chronologically
    split_index = int(len(X) * 0.8)

    X_train = X[:split_index]
    X_test = X[split_index:]

    y_train = y[:split_index]
    y_test = y[split_index:]

    print("Original Data Shape:", data.shape)
    print("Input Sequence Shape:", X.shape)
    print("Output Shape:", y.shape)

    print("\nTraining Samples:", len(X_train))
    print("Testing Samples:", len(X_test))

    print("\nFirst Input Sequence:")
    print(X_train[0].flatten())

    print("Expected Next Value:", y_train[0])


if __name__ == "__main__":
    main()