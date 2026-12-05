
# Feature Scaling

import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)


def main():
    # Generate sample dataset
    X, y = make_classification(
        n_samples=200,
        n_features=4,
        n_informative=3,
        n_redundant=1,
        random_state=42
    )

    # Create features with different scales
    X = pd.DataFrame(
        X,
        columns=[
            "Feature_1",
            "Feature_2",
            "Feature_3",
            "Feature_4"
        ]
    )

    X["Feature_2"] *= 100
    X["Feature_3"] *= 1000

    X_train, X_test = train_test_split(
        X,
        test_size=0.2,
        random_state=42
    )

    print("ORIGINAL DATA")
    print("-------------")
    print(X_train.head(3).round(2))

    # Different scaling techniques
    scalers = {
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler()
    }

    for name, scaler in scalers.items():

        # Fit on training data and transform
        train_scaled = scaler.fit_transform(X_train)

        # Transform test data using the fitted scaler
        test_scaled = scaler.transform(X_test)

        scaled_df = pd.DataFrame(
            train_scaled,
            columns=X.columns
        )

        print(f"\n{name}")
        print("-" * len(name))
        print(scaled_df.head(3).round(2))

        print("Training shape:", train_scaled.shape)
        print("Testing shape:", test_scaled.shape)


if __name__ == "__main__":
    main()