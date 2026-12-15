import tensorflow as tf
import numpy as np


def main():
    tf.keras.utils.set_random_seed(42)

    # Sample training text
    base_text = (
        "deep learning helps computers learn patterns from data. "
        "recurrent neural networks process sequential information. "
        "lstm networks remember useful information over time. "
    )

    text = base_text * 40

    # Create character vocabulary
    vocabulary = sorted(set(text))

    char_to_index = {
        char: index
        for index, char in enumerate(vocabulary)
    }

    index_to_char = {
        index: char
        for char, index in char_to_index.items()
    }

    sequence_length = 40

    # Prepare training sequences
    X = []
    y = []

    for i in range(0, len(text) - sequence_length, 3):
        sequence = text[i:i + sequence_length]
        next_char = text[i + sequence_length]

        X.append([
            char_to_index[char]
            for char in sequence
        ])

        y.append(char_to_index[next_char])

    X = np.array(X, dtype=np.int32)
    y = np.array(y, dtype=np.int32)

    # Build LSTM model
    model = tf.keras.Sequential([
        tf.keras.layers.Input(
            shape=(sequence_length,)
        ),

        tf.keras.layers.Embedding(
            input_dim=len(vocabulary),
            output_dim=32
        ),

        tf.keras.layers.LSTM(64),

        tf.keras.layers.Dense(
            len(vocabulary),
            activation="softmax"
        )
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Train model
    model.fit(
        X,
        y,
        epochs=10,
        batch_size=32,
        verbose=0
    )

    print("Text Generation Model Trained!")

    # Starting text
    seed_text = "deep learning helps computers"

    seed = (
        seed_text * 3
    )[-sequence_length:]

    encoded = [
        char_to_index[char]
        for char in seed
    ]

    generated_text = seed_text

    # Generate next 50 characters
    for _ in range(50):

        input_sequence = np.array(
            encoded[-sequence_length:],
            dtype=np.int32
        ).reshape(1, sequence_length)

        probabilities = model.predict(
            input_sequence,
            verbose=0
        )[0]

        next_index = int(np.argmax(probabilities))

        next_char = index_to_char[next_index]

        generated_text += next_char
        encoded.append(next_index)

    print("\nGenerated Text:")
    print(generated_text)


if __name__ == "__main__":
    main()