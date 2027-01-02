import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_score,
    recall_score
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_dataset():
    X, y = make_classification(
        n_samples=6000,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_classes=2,
        weights=[0.985, 0.015],
        flip_y=0.001,
        class_sep=1.3,
        random_state=42
    )

    columns = [
        f"transaction_feature_{i}"
        for i in range(1, 11)
    ]

    df = pd.DataFrame(X, columns=columns)
    df["fraud"] = y

    return df


def main():
    print("FRAUD DETECTION")
    print("-" * 45)

    df = create_dataset()

    df.to_csv(
        OUTPUT_DIR / "fraud_dataset.csv",
        index=False
    )

    print("Dataset Shape:", df.shape)

    print("\nClass Distribution:")
    print(df["fraud"].value_counts())

    X = df.drop(columns=["fraud"])
    y = df["fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    # Lower threshold to identify more potential fraud
    threshold = 0.30
    predictions = (probabilities >= threshold).astype(int)

    print("\nFraud Detection Results:")
    print("Threshold:", threshold)

    print("Precision:",
          round(precision_score(y_test, predictions), 4))

    print("Recall:",
          round(recall_score(y_test, predictions), 4))

    print("Average Precision:",
          round(average_precision_score(
              y_test, probabilities
          ), 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    joblib.dump(
        model,
        OUTPUT_DIR / "fraud_detection_model.pkl"
    )

    results = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "fraud_probability": probabilities,
        "predicted": predictions
    })

    results.to_csv(
        OUTPUT_DIR / "fraud_predictions.csv",
        index=False
    )

    print("\nModel and predictions saved.")
    print("Project completed successfully.")


if __name__ == "__main__":
    main()