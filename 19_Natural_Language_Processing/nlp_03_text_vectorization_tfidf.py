
import numpy as np

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

from sklearn.metrics.pairwise import cosine_similarity


def main():
    documents = [
        "Machine learning helps computers learn from data.",
        "Natural language processing works with human language.",
        "Machine learning and deep learning are important AI fields.",
        "Text analysis uses natural language processing.",
        "Deep learning uses neural networks to learn patterns."
    ]

    # Bag of Words
    count_vectorizer = CountVectorizer()

    count_matrix = count_vectorizer.fit_transform(documents)

    print("Bag of Words Vocabulary:")
    print(count_vectorizer.get_feature_names_out())

    print("\nBag of Words Matrix:")
    print(count_matrix.toarray())

    # TF-IDF
    tfidf_vectorizer = TfidfVectorizer()

    tfidf_matrix = tfidf_vectorizer.fit_transform(documents)

    print("\nTF-IDF Matrix Shape:")
    print(tfidf_matrix.shape)

    print("\nTF-IDF Matrix:")
    print(np.round(tfidf_matrix.toarray(), 2))

    # Calculate document similarity
    similarity = cosine_similarity(tfidf_matrix)

    print("\nDocument Similarity:")
    print(np.round(similarity, 2))


if __name__ == "__main__":
    main()


