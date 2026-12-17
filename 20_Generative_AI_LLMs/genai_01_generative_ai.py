import random
from collections import defaultdict


def build_markov_chain(text):
    words = text.split()
    chain = defaultdict(list)

    for i in range(len(words) - 1):
        chain[words[i]].append(words[i + 1])

    return chain


def generate_text(chain, start_word, length=15):
    current_word = start_word
    result = [current_word]

    for _ in range(length - 1):
        next_words = chain.get(current_word)

        if not next_words:
            break

        current_word = random.choice(next_words)
        result.append(current_word)

    return " ".join(result)


def main():
    text = """
    artificial intelligence helps people solve problems
    machine learning is a part of artificial intelligence
    deep learning uses neural networks
    artificial intelligence can generate new content
    machine learning helps computers learn from data
    """

    chain = build_markov_chain(text)

    print("GENERATIVE AI - TEXT GENERATION")
    print("-" * 40)

    generated = generate_text(chain, "artificial", 12)

    print("Generated Text:")
    print(generated)


if __name__ == "__main__":
    main()