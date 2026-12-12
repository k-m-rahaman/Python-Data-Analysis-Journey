import tensorflow as tf


def main():
    tf.keras.utils.set_random_seed(42)

    # Create a sample grayscale image
    image = tf.random.uniform(
        shape=(1, 28, 28, 1)
    )

    print("Original Image Shape:", image.shape)

    # Apply convolution
    convolution = tf.keras.layers.Conv2D(
        filters=8,
        kernel_size=3,
        activation="relu",
        padding="same"
    )

    conv_output = convolution(image)

    print("\nAfter Convolution:", conv_output.shape)

    # Apply max pooling
    pooling = tf.keras.layers.MaxPooling2D(
        pool_size=2
    )

    pooled_output = pooling(conv_output)

    print("After Max Pooling:", pooled_output.shape)


if __name__ == "__main__":
    main()