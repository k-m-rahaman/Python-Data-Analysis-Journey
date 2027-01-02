import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_dataset():
    rng = np.random.default_rng(42)
    n_samples = 3000

    age = rng.integers(21, 70, n_samples)
    income = rng.integers(20000, 150000, n_samples)
    credit_score = rng.integers(300, 851, n_samples)
    debt_ratio = rng.uniform(0.05, 0.75, n_samples)
    loan_amount = rng.integers(2000, 100000, n_samples)

    loan_income_ratio = loan_amount / income

    logit = (
        -1.4
        - (credit_score - 650) / 85
        + (debt_ratio - 0.30) * 3
        + (loan_income_ratio - 0.25) * 1.2
        - (age - 40) * 0.012
    )

    probability = 1 / (1 + np.exp(-logit))
    default = rng.binomial(1, probability)

    return pd.DataFrame({
        "age": age,
        "annual_income": income,
        "credit_score": credit_score,
        "debt_to_income": debt_ratio,
        "loan_amount": loan_amount,
        "default": default
    })


def main():
    print("CREDIT RISK PREDICTION")
    print("-" * 45)

    df = create_dataset()

    df.to_csv(
        OUTPUT_DIR / "credit_risk_dataset.csv",
        index=False
    )

    X = df.drop(columns=["default"])
    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("Accuracy:",
          round(accuracy_score(y_test, predictions), 4))

    print("Precision:",
          round(precision_score(y_test, predictions), 4))

    print("Recall:",
          round(recall_score(y_test, predictions), 4))

    print("F1 Score:",
          round(f1_score(y_test, predictions), 4))

    print("ROC-AUC:",
          round(roc_auc_score(y_test, probabilities), 4))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    joblib.dump(
        model,
        OUTPUT_DIR / "credit_risk_model.pkl"
    )

    # Predict a new loan application
    new_application = pd.DataFrame([{
        "age": 35,
        "annual_income": 60000,
        "credit_score": 680,
        "debt_to_income": 0.30,
        "loan_amount": 15000
    }])

    default_probability = model.predict_proba(
        new_application
    )[0][1]

    print("\nNew Application:")
    print("Default Probability:",
          round(default_probability * 100, 2), "%")

    print("\nModel saved successfully.")


if __name__ == "__main__":
    main()