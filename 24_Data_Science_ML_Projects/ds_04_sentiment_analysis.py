import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_dataset():
    products = [
        "app",
        "service",
        "device",
        "course",
        "experience"
    ]

    positive_adjectives = [
        "great",
        "excellent",
        "amazing",
        "reliable",
        "enjoyable",
        "impressive",
        "wonderful",
        "fantastic"
    ]

    negative_adjectives = [
        "bad",
        "terrible",
        "disappointing",
        "unreliable",
        "frustrating",
        "unpleasant",
        "awful",
        "poor"
    ]

    positive_templates = [
        "I love the {product}; it is {adjective}.",
        "The {product} is {adjective} and easy to use.",
        "Overall, a {adjective} {product}."
    ]

    negative_templates = [
        "I hate the {product}; it is {adjective}.",
        "The {product} is {adjective} and difficult to use.",
        "Overall, a {adjective} {product}."
    ]

    texts = []
    labels = []

    for product in products:
        for adjective in positive_adjectives:
            for template in positive_templates:
                texts.append(
                    template.format(
                        product=product,
                        adjective=adjective
                    )
                )
                labels.append("positive")

        for adjective in negative_adjectives:
            for template in negative_templates:
                texts.append(
                    template.format(
                        product=product,
                        adjective=adjective
                    )
                )
                labels.append("negative")

    return pd.DataFrame({
        "review": texts,
        "sentiment": labels
    })


def main():
    print("NLP SENTIMENT ANALYSIS")
    print("-" * 45)

    df = create_dataset()

    df.to_csv(
        OUTPUT_DIR / "sentiment_dataset.csv",
        index=False
    )

    X = df["review"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english"
            )
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("Accuracy:", round(
        accuracy_score(y_test, predictions), 4
    ))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Save model
    joblib.dump(
        model,
        OUTPUT_DIR / "sentiment_model.pkl"
    )

    # Test custom reviews
    custom_reviews = [
        "The app is fantastic and easy to use.",
        "The service was terrible and frustrating.",
        "This course is excellent."
    ]

    custom_predictions = model.predict(custom_reviews)

    print("\nCustom Review Predictions:")

    for review, prediction in zip(
        custom_reviews,
        custom_predictions
    ):
        print("\nReview:", review)
        print("Sentiment:", prediction)

    results = pd.DataFrame({
        "review": custom_reviews,
        "predicted_sentiment": custom_predictions
    })

    results.to_csv(
        OUTPUT_DIR / "custom_sentiment_predictions.csv",
        index=False
    )

    print("\nProject completed successfully.")


if __name__ == "__main__":
    main()