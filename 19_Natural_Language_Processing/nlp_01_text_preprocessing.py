
import re


def clean_text(text):
    # Convert text to lowercase
    text = text.lower()

    # Remove punctuation and special characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def main():
    text = """
    Natural Language Processing (NLP) helps computers
    understand human language! NLP is used in chatbots,
    search engines, and sentiment analysis.
    """

    print("Original Text:")
    print(text)

    # Clean text
    cleaned = clean_text(text)

    print("\nCleaned Text:")
    print(cleaned)

    # Tokenize text
    tokens = cleaned.split()

    print("\nTokens:")
    print(tokens)

    # Remove stopwords
    stop_words = {
        "a", "an", "and", "are", "as",
        "for", "in", "is", "of", "the",
        "to", "with"
    }

    filtered_tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    print("\nAfter Stopword Removal:")
    print(filtered_tokens)


if __name__ == "__main__":
    main()
