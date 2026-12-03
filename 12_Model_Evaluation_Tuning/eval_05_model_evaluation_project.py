
# Complete Model Evaluation Project

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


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
        LogisticRegression(max_iter=3000)
    )

    # Configure cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Evaluation metrics
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    # Cross-validation on training data
    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    print("CROSS-VALIDATION RESULTS")
    print("------------------------")

    for metric in scoring:
        scores = cv_results[f"test_{metric}"]
        print(
            f"{metric.upper()}: "
            f"{scores.mean():.4f}"
        )

    # Train final model on all training data
    model.fit(X_train, y_train)

    # Test predictions
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\nFINAL TEST RESULTS")
    print("------------------")

    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Precision:", round(precision_score(y_test, predictions), 4))
    print("Recall:", round(recall_score(y_test, predictions), 4))
    print("F1 Score:", round(f1_score(y_test, predictions), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))

    print("\nCONFUSION MATRIX")
    print("----------------")
    print(confusion_matrix(y_test, predictions))

    print("\nCLASSIFICATION REPORT")
    print("---------------------")
    print(classification_report(
        y_test,
        predictions,
        target_names=data.target_names
    ))


if __name__ == "__main__":
    main()
