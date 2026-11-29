
# Gradient Boosting Classification

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report


def main():
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("GRADIENT BOOSTING")
    print("-----------------")
    print("Number of estimators:", 100)
    print("Learning rate:", 0.1)

    print(
        "Accuracy:",
        round(accuracy_score(y_test, predictions) * 100, 2),
        "%"
    )

    print("\nCLASSIFICATION REPORT")
    print("---------------------")
    print(classification_report(
        y_test,
        predictions,
        target_names=data.target_names
    ))

    print("\nTOP 5 IMPORTANT FEATURES")
    print("------------------------")

    importance = model.feature_importances_

    sorted_features = sorted(
        zip(data.feature_names, importance),
        key=lambda item: item[1],
        reverse=True
    )

    for feature, score in sorted_features[:5]:
        print(feature, ":", round(score, 4))


if __name__ == "__main__":
    main()
