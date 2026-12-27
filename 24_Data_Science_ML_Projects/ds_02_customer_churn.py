import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_dataset():
    rng = np.random.default_rng(42)
    n_samples = 1200

    tenure = rng.integers(1, 73, n_samples)
    monthly_charges = rng.uniform(25, 120, n_samples)
    support_calls = rng.integers(0, 11, n_samples)

    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        n_samples,
        p=[0.55, 0.25, 0.20]
    )

    contract_effect = np.where(
        contract_type == "Month-to-month",
        1.0,
        np.where(contract_type == "Two year", -0.8, 0)
    )

    logit = (
        -1.3
        - 0.035 * tenure
        + 0.025 * (monthly_charges - 70)
        + 0.32 * support_calls
        + contract_effect
    )

    probability = 1 / (1 + np.exp(-logit))

    churn = rng.binomial(1, probability)

    return pd.DataFrame({
        "tenure_months": tenure,
        "monthly_charges": monthly_charges,
        "support_calls": support_calls,
        "contract_type": contract_type,
        "churn": churn
    })


def main():
    print("CUSTOMER CHURN PREDICTION")
    print("-" * 45)

    df = create_dataset()

    df.to_csv(
        OUTPUT_DIR / "customer_churn.csv",
        index=False
    )

    X = df.drop(columns=["churn"])
    y = df["churn"]

    numeric_features = [
        "tenure_months",
        "monthly_charges",
        "support_calls"
    ]

    categorical_features = ["contract_type"]

    preprocessor = ColumnTransformer([
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    print("Accuracy:", round(
        accuracy_score(y_test, predictions), 4
    ))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Not Churned", "Churned"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Save model
    joblib.dump(
        pipeline,
        OUTPUT_DIR / "customer_churn_model.pkl"
    )

    # Save predictions
    results = pd.DataFrame({
        "actual": y_test.values,
        "predicted": predictions
    })

    results.to_csv(
        OUTPUT_DIR / "churn_predictions.csv",
        index=False
    )

    # Test a new customer
    new_customer = pd.DataFrame([{
        "tenure_months": 5,
        "monthly_charges": 95,
        "support_calls": 7,
        "contract_type": "Month-to-month"
    }])

    churn_probability = pipeline.predict_proba(
        new_customer
    )[0][1]

    print("\nNew Customer Churn Probability:")
    print(round(churn_probability * 100, 2), "%")

    print("\nProject completed successfully.")


if __name__ == "__main__":
    main()