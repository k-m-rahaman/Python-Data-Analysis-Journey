
# Neural Network Classification using MLP

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


def main():
    # Load handwritten digits dataset
    digits = load_digits()

    X = digits.data
    y = digits.target

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create neural network model
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=500,
            early_stopping=True,
            random_state=42
        )
    )

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_test)

    # Evaluate model
    accuracy = accuracy_score(y_test, predictions)

    print("NEURAL NETWORK CLASSIFICATION")
    print("-----------------------------")

    print("Dataset: Handwritten Digits")
    print("Total samples:", len(X))
    print("Total features:", X.shape[1])
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nMODEL DETAILS")
    print("-------------")
    print("Hidden layers: 64 and 32 neurons")
    print("Activation: ReLU")
    print("Optimizer: Adam")

    print("\nMODEL ACCURACY")
    print("--------------")
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nSAMPLE PREDICTIONS")
    print("------------------")

    for i in range(10):
        print(
            f"Actual: {y_test[i]} "
            f"| Predicted: {predictions[i]}"
        )

    print("\nCONFUSION MATRIX")
    print("----------------")
    print(confusion_matrix(y_test, predictions))


if __name__ == "__main__":
    main()
