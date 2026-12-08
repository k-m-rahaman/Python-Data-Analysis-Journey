
# Neural Network from Scratch
# Solving the XOR Problem using Backpropagation

import numpy as np


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def main():
    np.random.seed(42)

    # XOR input data
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=float)

    # Expected outputs
    y = np.array([
        [0],
        [1],
        [1],
        [0]
    ], dtype=float)

    # Initialize weights and biases
    input_neurons = 2
    hidden_neurons = 4
    output_neurons = 1

    W1 = np.random.randn(input_neurons, hidden_neurons) * 0.5
    b1 = np.zeros((1, hidden_neurons))

    W2 = np.random.randn(hidden_neurons, output_neurons) * 0.5
    b2 = np.zeros((1, output_neurons))

    learning_rate = 1.0
    epochs = 15000
    samples = len(X)

    # Training process
    for epoch in range(epochs):

        # FORWARD PROPAGATION
        z1 = np.dot(X, W1) + b1
        a1 = sigmoid(z1)

        z2 = np.dot(a1, W2) + b2
        a2 = sigmoid(z2)

        # BACKPROPAGATION
        dz2 = (a2 - y) / samples

        dW2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = np.dot(dz2, W2.T)
        dz1 = da1 * a1 * (1 - a1)

        dW1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # UPDATE WEIGHTS AND BIASES
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

    # Calculate final predictions
    z1 = np.dot(X, W1) + b1
    a1 = sigmoid(z1)

    z2 = np.dot(a1, W2) + b2
    predictions = sigmoid(z2)

    # Calculate final loss
    loss = -np.mean(
        y * np.log(predictions + 1e-9)
        + (1 - y) * np.log(1 - predictions + 1e-9)
    )

    print("NEURAL NETWORK FROM SCRATCH")
    print("---------------------------")

    print("Training epochs:", epochs)
    print("Learning rate:", learning_rate)
    print("Final loss:", round(loss, 6))

    print("\nXOR PREDICTIONS")
    print("---------------")

    for i in range(len(X)):
        predicted_class = int(predictions[i][0] >= 0.5)

        print(
            f"Input: {X[i].astype(int)} "
            f"| Expected: {int(y[i][0])} "
            f"| Predicted: {predicted_class} "
            f"| Probability: {predictions[i][0]:.4f}"
        )


if __name__ == "__main__":
    main()
