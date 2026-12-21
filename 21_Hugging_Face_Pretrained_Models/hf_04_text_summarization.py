from transformers import pipeline


def main():
    print("PRETRAINED TEXT SUMMARIZATION")
    print("-" * 45)

    summarizer = pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-6-6",
        device=-1
    )

    article = """
    Artificial intelligence is becoming an important part of modern life.
    It is used in healthcare, education, banking, transportation and business.
    Machine learning allows computers to identify patterns and learn from data.
    Deep learning uses neural networks to solve more complex problems.
    Generative AI can create text, images, audio and computer code.
    Many organizations are using these technologies to improve productivity
    and automate repetitive tasks. However, responsible AI development is
    important because these systems can produce incorrect or biased results.
    """

    summary = summarizer(
        article,
        max_length=60,
        min_length=25,
        do_sample=False,
        truncation=True
    )

    print("Original Article:")
    print(article)

    print("\nGenerated Summary:")
    print(summary[0]["summary_text"])


if __name__ == "__main__":
    main()