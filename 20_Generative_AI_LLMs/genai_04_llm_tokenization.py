import re


class SimpleTokenizer:

    def __init__(self):
        self.vocabulary = {
            "<PAD>": 0,
            "<UNK>": 1
        }

    def fit(self, text):
        words = re.findall(r"\b\w+\b|[^\w\s]", text.lower())

        for word in words:
            if word not in self.vocabulary:
                self.vocabulary[word] = len(self.vocabulary)

    def encode(self, text):
        words = re.findall(r"\b\w+\b|[^\w\s]", text.lower())

        return [
            self.vocabulary.get(word, self.vocabulary["<UNK>"])
            for word in words
        ]

    def decode(self, token_ids):
        reverse_vocabulary = {
            value: key for key, value in self.vocabulary.items()
        }

        return [
            reverse_vocabulary.get(token_id, "<UNK>")
            for token_id in token_ids
        ]


def main():
    text = "Artificial intelligence is changing the world."

    tokenizer = SimpleTokenizer()
    tokenizer.fit(text)

    tokens = tokenizer.encode(text)

    print("LLM TOKENIZATION")
    print("-" * 40)

    print("Original Text:", text)
    print("Vocabulary:", tokenizer.vocabulary)
    print("Token IDs:", tokens)
    print("Decoded Tokens:", tokenizer.decode(tokens))


if __name__ == "__main__":
    main()



    