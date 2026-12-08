
# Forward Propagation

import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def main():
    # Input data: 2 features
    X = np.array([[0.5, 0.8]])

    # Weights and biases for hidden layer
    W1 = np.array([
        [0.2, 0.4, 0.6],
        [0.1, 0.3, 0.5]
    ])

    b1 = np.array([[0.1, 0.1, 0.1]])

    # Weights and bias for output layer
    W2 = np.array([
        [0.3],
        [0.5],
        [0.7]
    ])

    b2 = np.array([[0.2]])

    print("FORWARD PROPAGATION")
    print("-------------------")

    print("Input:")
    print(X)

    # Hidden layer calculation
    z1 = np.dot(X, W1) + b1

    # Apply ReLU activation
    a1 = np.maximum(0, z1)

    print("\nHidden Layer Output:")
    print(a1.round(3))

    # Output layer calculation
    z2 = np.dot(a1, W2) + b2

    # Apply sigmoid activation
    output = sigmoid(z2)

    print("\nFinal Output:")
    print(output.round(4))

    print("\nPredicted Class:")
    print((output >= 0.5).astype(int))


if __name__ == "__main__":
    main()
