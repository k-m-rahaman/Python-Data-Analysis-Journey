
# Grid Search Cross-Validation

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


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

    # Create pipeline
    model = make_pipeline(
        StandardScaler(),
        SVC()
    )

    # Define hyperparameter combinations
    param_grid = [
        {
            "svc__kernel": ["linear"],
            "svc__C": [0.1, 1, 10]
        },
        {
            "svc__kernel": ["rbf"],
            "svc__C": [0.1, 1, 10],
            "svc__gamma": ["scale", "auto"]
        }
    ]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Create Grid Search
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1
    )

    # Train and search
    grid_search.fit(X_train, y_train)

    # Best model
    best_model = grid_search.best_estimator_

    # Test predictions
    predictions = best_model.predict(X_test)

    print("GRID SEARCH CROSS-VALIDATION")
    print("----------------------------")

    print("Best Parameters:")
    print(grid_search.best_params_)

    print("\nBest Cross-Validation Accuracy:")
    print(round(grid_search.best_score_ * 100, 2), "%")

    print("\nTesting Accuracy:")
    print(round(accuracy_score(y_test, predictions) * 100, 2), "%")

    print("\nCLASSIFICATION REPORT")
    print("---------------------")

    print(classification_report(
        y_test,
        predictions,
        target_names=data.target_names
    ))


if __name__ == "__main__":
    main()
