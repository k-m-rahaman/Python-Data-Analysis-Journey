
# Overfitting and Underfitting

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


def main():
    # Generate sample dataset
    X, y = make_moons(
        n_samples=500,
        noise=0.30,
        random_state=42
    )

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Different tree depths
    depths = [1, 2, 3, 5, None]

    print("OVERFITTING AND UNDERFITTING")
    print("---------------------------")

    print(f"{'Tree Depth':<15}{'Train Accuracy':<20}{'Test Accuracy':<20}")
    print("-" * 55)

    for depth in depths:
        model = DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        )

        # Train model
        model.fit(X_train, y_train)

        # Predictions
        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        # Calculate accuracy
        train_accuracy = accuracy_score(
            y_train,
            train_predictions
        )

        test_accuracy = accuracy_score(
            y_test,
            test_predictions
        )

        depth_name = str(depth) if depth is not None else "Unlimited"

        print(
            f"{depth_name:<15}"
            f"{train_accuracy * 100:<20.2f}"
            f"{test_accuracy * 100:<20.2f}"
        )

    print("\nINTERPRETATION")
    print("--------------")
    print("Very low training and testing accuracy: possible underfitting.")
    print("High training but much lower testing accuracy: possible overfitting.")
    print("Similar, strong training and testing accuracy: better generalization.")


if __name__ == "__main__":
    main()
