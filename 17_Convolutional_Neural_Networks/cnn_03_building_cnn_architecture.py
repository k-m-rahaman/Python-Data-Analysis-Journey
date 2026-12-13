import tensorflow as tf


def main():
    # Create CNN model
    model = tf.keras.Sequential([

        # Input layer
        tf.keras.layers.Input(
            shape=(28, 28, 1)
        ),

        # First convolution layer
        tf.keras.layers.Conv2D(
            16,
            kernel_size=3,
            activation="relu",
            padding="same"
        ),

        # First pooling layer
        tf.keras.layers.MaxPooling2D(
            pool_size=2
        ),

        # Second convolution layer
        tf.keras.layers.Conv2D(
            32,
            kernel_size=3,
            activation="relu",
            padding="same"
        ),

        # Second pooling layer
        tf.keras.layers.MaxPooling2D(
            pool_size=2
        ),

        # Convert feature maps into a vector
        tf.keras.layers.Flatten(),

        # Fully connected layer
        tf.keras.layers.Dense(
            64,
            activation="relu"
        ),

        # Output layer for 10 digits
        tf.keras.layers.Dense(
            10,
            activation="softmax"
        )
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Display architecture
    model.summary()


if __name__ == "__main__":
    main()