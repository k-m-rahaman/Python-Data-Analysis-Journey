
# Feature Selection

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def main():
    # Load dataset
    data = load_breast_cancer()

    X = data.data
    y = data.target

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train a model using all features
    original_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000)
    )

    original_model.fit(X_train, y_train)

    original_predictions = original_model.predict(X_test)

    original_accuracy = accuracy_score(
        y_test,
        original_predictions
    )

    # Select the 10 best features
    selector = SelectKBest(
        score_func=f_classif,
        k=10
    )

    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)

    # Get selected feature names
    selected_features = data.feature_names[selector.get_support()]

    # Train model using selected features
    selected_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000)
    )

    selected_model.fit(X_train_selected, y_train)

    selected_predictions = selected_model.predict(X_test_selected)

    selected_accuracy = accuracy_score(
        y_test,
        selected_predictions
    )

    print("FEATURE SELECTION")
    print("-----------------")

    print("Original number of features:", X.shape[1])
    print("Selected number of features:", X_train_selected.shape[1])

    print("\nSELECTED FEATURES")
    print("-----------------")

    for feature in selected_features:
        print(feature)

    print("\nMODEL COMPARISON")
    print("----------------")

    print(
        "All Features Accuracy:",
        round(original_accuracy * 100, 2),
        "%"
    )

    print(
        "Selected Features Accuracy:",
        round(selected_accuracy * 100, 2),
        "%"
    )


if __name__ == "__main__":
    main()
