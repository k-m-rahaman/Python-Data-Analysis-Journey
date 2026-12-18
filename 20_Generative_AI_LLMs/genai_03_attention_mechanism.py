import numpy as np


def softmax(values):
    exp_values = np.exp(values - np.max(values, axis=-1, keepdims=True))
    return exp_values / np.sum(exp_values, axis=-1, keepdims=True)


def scaled_dot_product_attention(query, key, value):
    dimension = query.shape[-1]

    scores = np.matmul(query, key.T)

    scores = scores / np.sqrt(dimension)

    attention_weights = softmax(scores)

    output = np.matmul(attention_weights, value)

    return output, attention_weights


def main():
    query = np.array([
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    key = np.array([
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    value = np.array([
        [10.0, 20.0],
        [30.0, 40.0]
    ])

    output, weights = scaled_dot_product_attention(
        query, key, value
    )

    print("ATTENTION MECHANISM")
    print("-" * 40)

    print("Attention Weights:")
    print(weights)

    print("\nAttention Output:")
    print(output)


if __name__ == "__main__":
    main()