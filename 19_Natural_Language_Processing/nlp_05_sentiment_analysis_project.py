
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


def main():
    # Positive reviews
    positive_reviews = [
        "The movie was wonderful and beautifully acted",
        "I loved this product it works perfectly",
        "The food was delicious and service was excellent",
        "An amazing experience I would happily return",
        "The staff were friendly and helpful",
        "This app is easy to use and very useful",
        "The delivery was quick and the package was perfect",
        "I am very happy with my purchase",
        "The quality is excellent and worth the price",
        "Fantastic performance and great customer support",
        "Really enjoyed the show it was entertaining",
        "The hotel room was clean comfortable and quiet",
        "This is a brilliant solution to my problem",
        "Everything worked smoothly and I recommend it",
        "Great value for money and excellent quality",
        "The course was informative engaging and helpful",
        "Wonderful customer service solved my issue",
        "The phone has a beautiful design and fast performance",
        "I had a positive experience from start to finish",
        "Very satisfied with the results",
        "Superb product and friendly service",
        "Excellent experience and I will buy again",
        "Beautifully made and works as expected",
        "The team was professional and supportive",
        "Really great quality and fast delivery"
    ]

    # Negative reviews
    negative_reviews = [
        "The movie was boring and poorly acted",
        "I hate this product it stopped working",
        "The food was awful and service was terrible",
        "A disappointing experience I would never return",
        "The staff were rude and unhelpful",
        "This app is confusing and completely useless",
        "The delivery was late and the package was damaged",
        "I am very unhappy with my purchase",
        "The quality is poor and not worth the price",
        "Terrible performance and awful customer support",
        "I did not enjoy the show it was boring",
        "The hotel room was dirty uncomfortable and noisy",
        "This is a useless solution to my problem",
        "Everything failed and I cannot recommend it",
        "Poor value for money and terrible quality",
        "The course was confusing boring and unhelpful",
        "Awful customer service did not solve my issue",
        "The phone has a bad design and slow performance",
        "I had a negative experience from start to finish",
        "Very disappointed with the results",
        "Bad product and unfriendly service",
        "Terrible experience and I will not buy again",
        "Poorly made and does not work as expected",
        "The team was unprofessional and unsupportive",
        "Low quality and extremely slow delivery"
    ]

    # Combine data
    reviews = positive_reviews + negative_reviews

    labels = (
        [1] * len(positive_reviews)
        + [0] * len(negative_reviews)
    )

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        reviews,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels
    )

    # Create machine learning pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(ngram_range=(1, 2))
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    # Train model
    model.fit(X_train, y_train)

    # Evaluate model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Sentiment Analysis Accuracy:",
          round(accuracy, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Negative", "Positive"],
            zero_division=0
        )
    )

    # Test new reviews
    new_reviews = [
        "The product is excellent and I love it",
        "This was a terrible purchase and I am disappointed",
        "The service was wonderful and very helpful"
    ]

    new_predictions = model.predict(new_reviews)

    print("\nNew Review Predictions:")

    for review, prediction in zip(
        new_reviews, new_predictions
    ):
        sentiment = (
            "Positive" if prediction == 1
            else "Negative"
        )

        print("\nReview:", review)
        print("Sentiment:", sentiment)


if __name__ == "__main__":
    main()





