
# Activation Functions

import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def relu(x):
    return np.maximum(0, x)


def tanh(x):
    return np.tanh(x)


def softmax(x):
    exp_values = np.exp(x - np.max(x))
    return exp_values / np.sum(exp_values)


def main():
    values = np.array([-2, -1, 0, 1, 2])

    print("ACTIVATION FUNCTIONS")
    print("--------------------")

    print("\nOriginal Values:")
    print(values)

    print("\n1. SIGMOID")
    print(sigmoid(values).round(3))

    print("\n2. RELU")
    print(relu(values))

    print("\n3. TANH")
    print(tanh(values).round(3))

    print("\n4. SOFTMAX")
    logits = np.array([1.0, 2.0, 3.0])
    probabilities = softmax(logits)

    print("Input:", logits)
    print("Probabilities:", probabilities.round(3))
    print("Probability Sum:", round(probabilities.sum(), 3))


if __name__ == "__main__":
    main()
