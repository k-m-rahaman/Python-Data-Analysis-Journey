
# Cross-Validation

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def main():
    # Load dataset
    data = load_breast_cancer()
    X, y = data.data, data.target

    # Create a machine learning pipeline
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000)
    )

    # Create 5-fold cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Evaluate model using cross-validation
    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1
    )

    print("CROSS-VALIDATION")
    print("----------------")

    for index, score in enumerate(scores, start=1):
        print(f"Fold {index} Accuracy: {score * 100:.2f}%")

    print("\nOVERALL PERFORMANCE")
    print("-------------------")

    print("Mean Accuracy:", round(scores.mean() * 100, 2), "%")
    print("Standard Deviation:", round(scores.std(), 4))


if __name__ == "__main__":
    main()
