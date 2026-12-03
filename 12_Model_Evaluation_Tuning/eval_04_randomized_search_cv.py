
# Randomized Search Cross-Validation

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def main():
    # Load dataset
    data = load_breast_cancer()
    X, y = data.data, data.target

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create Random Forest model
    model = RandomForestClassifier(random_state=42)

    # Define parameter options
    param_distributions = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 5, 10, 15],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"]
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Create Randomized Search
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=15,
        cv=cv,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1
    )

    # Train and search
    random_search.fit(X_train, y_train)

    # Get best model
    best_model = random_search.best_estimator_

    # Test predictions
    predictions = best_model.predict(X_test)

    print("RANDOMIZED SEARCH CV")
    print("--------------------")

    print("Best Parameters:")
    print(random_search.best_params_)

    print("\nBest Cross-Validation Accuracy:")
    print(round(random_search.best_score_ * 100, 2), "%")

    print("\nTesting Accuracy:")
    print(round(accuracy_score(y_test, predictions) * 100, 2), "%")


if __name__ == "__main__":
    main()
