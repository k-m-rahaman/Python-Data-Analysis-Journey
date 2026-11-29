
# Naive Bayes Classification

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report


def main():
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create Gaussian Naive Bayes model
    model = GaussianNB()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("NAIVE BAYES CLASSIFICATION")
    print("--------------------------")
    print("Algorithm: Gaussian Naive Bayes")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nCLASSIFICATION REPORT")
    print("---------------------")
    print(classification_report(
        y_test,
        predictions,
        target_names=data.target_names
    ))


if __name__ == "__main__":
    main()
