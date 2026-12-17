import tensorflow as tf


def main():
    print("TRANSFORMER ARCHITECTURE")
    print("-" * 40)

    # Batch size = 1
    # Sequence length = 5
    # Embedding dimension = 16
    input_data = tf.random.normal((1, 5, 16))

    attention_layer = tf.keras.layers.MultiHeadAttention(
        num_heads=2,
        key_dim=8
    )

    output = attention_layer(
        query=input_data,
        value=input_data,
        key=input_data
    )

    print("Input Shape:", input_data.shape)
    print("Attention Output Shape:", output.shape)

    print("\nTransformer components:")
    print("1. Token Embeddings")
    print("2. Positional Information")
    print("3. Multi-Head Attention")
    print("4. Feed Forward Network")
    print("5. Output Layer")


if __name__ == "__main__":
    main()