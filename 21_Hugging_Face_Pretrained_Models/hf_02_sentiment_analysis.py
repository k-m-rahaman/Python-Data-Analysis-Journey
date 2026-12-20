from transformers import pipeline


def main():
    print("PRETRAINED SENTIMENT ANALYSIS")
    print("-" * 45)

    classifier = pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        device=-1
    )

    texts = [
        "This course is excellent. I learned a lot.",
        "The product is terrible and I am disappointed.",
        "The service was okay, nothing special."
    ]

    results = classifier(texts, truncation=True)

    for text, result in zip(texts, results):
        print("\nText:", text)
        print("Sentiment:", result["label"])
        print("Confidence:", round(result["score"], 4))


if __name__ == "__main__":
    main()