
# Machine Learning Model Comparison

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def main():
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf")
        ),

        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5)
        ),

        "Naive Bayes": GaussianNB(),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    results = []

    print("MACHINE LEARNING MODEL COMPARISON")
    print("---------------------------------")

    for name, model in models.items():
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)

        results.append((name, accuracy, precision, recall, f1))

    print("\nMODEL PERFORMANCE")
    print("-----------------")

    print(
        f"{'Model':<22}"
        f"{'Accuracy':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1 Score':<12}"
    )

    print("-" * 70)

    for name, accuracy, precision, recall, f1 in results:
        print(
            f"{name:<22}"
            f"{accuracy:<12.3f}"
            f"{precision:<12.3f}"
            f"{recall:<12.3f}"
            f"{f1:<12.3f}"
        )

    best_model = max(results, key=lambda item: item[1])

    print("\nBEST MODEL BY ACCURACY")
    print("----------------------")
    print("Model:", best_model[0])
    print("Accuracy:", round(best_model[1] * 100, 2), "%")


if __name__ == "__main__":
    main()
