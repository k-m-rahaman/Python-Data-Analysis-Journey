
# Perceptron

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, confusion_matrix


def main():
    # Load Iris dataset
    iris = load_iris()

    # Use two classes for binary classification
    X = iris.data[:100]
    y = iris.target[:100]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create Perceptron model
    model = make_pipeline(
        StandardScaler(),
        Perceptron(max_iter=1000, eta0=0.1, random_state=42)
    )

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_test)

    # Evaluate model
    accuracy = accuracy_score(y_test, predictions)

    print("PERCEPTRON")
    print("----------")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nCONFUSION MATRIX")
    print("----------------")
    print(confusion_matrix(y_test, predictions))


if __name__ == "__main__":
    main()
