
# PCA - Dimensionality Reduction

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def main():
    # Load Wine dataset
    data = load_wine()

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

    # Standardize features
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model using original features
    original_model = LogisticRegression(max_iter=3000)

    original_model.fit(X_train_scaled, y_train)

    original_predictions = original_model.predict(X_test_scaled)

    original_accuracy = accuracy_score(
        y_test,
        original_predictions
    )

    # Apply PCA while retaining 95% variance
    pca = PCA(n_components=0.95)

    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # Train model using reduced features
    pca_model = LogisticRegression(max_iter=3000)

    pca_model.fit(X_train_pca, y_train)

    pca_predictions = pca_model.predict(X_test_pca)

    pca_accuracy = accuracy_score(
        y_test,
        pca_predictions
    )

    print("PRINCIPAL COMPONENT ANALYSIS")
    print("----------------------------")

    print("Original features:", X.shape[1])
    print("Reduced features:", X_train_pca.shape[1])

    print(
        "Explained variance:",
        round(pca.explained_variance_ratio_.sum() * 100, 2),
        "%"
    )

    print("\nMODEL COMPARISON")
    print("----------------")

    print(
        "Original Model Accuracy:",
        round(original_accuracy * 100, 2),
        "%"
    )

    print(
        "PCA Model Accuracy:",
        round(pca_accuracy * 100, 2),
        "%"
    )


if __name__ == "__main__":
    main()
