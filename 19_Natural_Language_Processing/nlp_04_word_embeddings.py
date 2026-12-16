
import tensorflow as tf
import numpy as np


def main():
    tf.keras.utils.set_random_seed(42)

    # Sample sentences
    sentences = [
        "Deep learning models learn patterns from data",
        "Natural language processing analyzes text data",
        "Word embeddings represent words as vectors",
        "Neural networks learn useful representations",
        "Text models understand language patterns"
    ]

    # Convert text into numerical sequences
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=100,
        output_mode="int",
        output_sequence_length=8
    )

    vectorizer.adapt(sentences)

    encoded = vectorizer(
        tf.constant(sentences)
    )

    vocabulary = vectorizer.get_vocabulary()

    print("Vocabulary:")
    print(vocabulary)

    print("\nVocabulary Size:")
    print(len(vocabulary))

    print("\nEncoded Sentences:")
    print(encoded.numpy())

    # Create embedding layer
    embedding = tf.keras.layers.Embedding(
        input_dim=len(vocabulary),
        output_dim=8
    )

    # Convert word IDs into embedding vectors
    embedding_output = embedding(encoded)

    print("\nEncoded Shape:")
    print(encoded.shape)

    print("\nEmbedding Shape:")
    print(embedding_output.shape)

    print("\nFirst Word Embedding:")
    print(np.round(
        embedding_output[0, 0].numpy(), 3
    ))


if __name__ == "__main__":
    main()




