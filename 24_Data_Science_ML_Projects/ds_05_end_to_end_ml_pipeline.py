import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    print("END-TO-END MACHINE LEARNING PIPELINE")
    print("-" * 50)

    # Step 1: Load dataset
    dataset = load_wine(as_frame=True)

    X = dataset.data
    y = dataset.target

    print("\nDataset Shape:", X.shape)
    print("Number of Features:", X.shape[1])
    print("Number of Classes:", len(dataset.target_names))

    # Save dataset
    df = X.copy()
    df["target"] = y

    df.to_csv(
        OUTPUT_DIR / "wine_dataset.csv",
        index=False
    )

    # Step 2: Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Step 3: Create ML pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            RandomForestClassifier(random_state=42)
        )
    ])

    # Step 4: Hyperparameter tuning
    parameters = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 5, 10]
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameters,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    print("\nTraining and tuning model...")

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    print("\nBest Parameters:")
    print(search.best_params_)

    # Step 5: Evaluate model
    predictions = best_model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\nTest Accuracy:", round(accuracy, 4))

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        target_names=dataset.target_names,
        zero_division=0
    ))

    # Step 6: Save trained model
    joblib.dump(
        best_model,
        OUTPUT_DIR / "wine_classification_model.pkl"
    )

    # Step 7: Save predictions
    results = pd.DataFrame({
        "actual_class": [
            dataset.target_names[i] for i in y_test
        ],
        "predicted_class": [
            dataset.target_names[i] for i in predictions
        ]
    })

    results.to_csv(
        OUTPUT_DIR / "wine_predictions.csv",
        index=False
    )

    # Step 8: Confusion matrix visualization
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=dataset.target_names,
        cmap="Blues"
    )

    plt.title("Wine Classification Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "wine_confusion_matrix.png"
    )

    plt.close()

    # Step 9: Test saved model with a new sample
    sample = X_test.iloc[[0]]

    loaded_model = joblib.load(
        OUTPUT_DIR / "wine_classification_model.pkl"
    )

    predicted_class = loaded_model.predict(sample)[0]

    print("\nNew Prediction:")
    print("Predicted Wine Class:", dataset.target_names[predicted_class])

    print("\nModel saved successfully.")
    print("End-to-end pipeline completed.")


if __name__ == "__main__":
    main()