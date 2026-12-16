
import nltk

from nltk.tokenize import TreebankWordTokenizer
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import wordnet


def ensure_wordnet():
    try:
        wordnet.ensure_loaded()
    except LookupError:
        print("Downloading WordNet dataset...")
        if not nltk.download("wordnet", quiet=True):
            raise RuntimeError("Could not download WordNet.")
        wordnet.ensure_loaded()


def main():
    ensure_wordnet()

    text = (
        "The students are studying natural language processing. "
        "They were running and playing games."
    )

    # Tokenization
    tokenizer = TreebankWordTokenizer()
    tokens = tokenizer.tokenize(text)

    words = [
        word for word in tokens
        if word.isalpha()
    ]

    print("Original Text:")
    print(text)

    print("\nTokens:")
    print(words)

    # Stemming
    stemmer = PorterStemmer()

    stemmed_words = [
        stemmer.stem(word)
        for word in words
    ]

    print("\nStemmed Words:")
    print(stemmed_words)

    # Lemmatization
    lemmatizer = WordNetLemmatizer()

    examples = [
        ("running", wordnet.VERB),
        ("flies", wordnet.VERB),
        ("studies", wordnet.VERB),
        ("cars", wordnet.NOUN),
        ("better", wordnet.ADJ),
        ("playing", wordnet.VERB)
    ]

    print("\nLemmatization:")

    for word, pos in examples:
        lemma = lemmatizer.lemmatize(word, pos=pos)
        print(word, "->", lemma)


if __name__ == "__main__":
    main()
