
# Categorical Data Encoding

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


def main():
    # Create sample dataset
    data = pd.DataFrame({
        "City": [
            "Kolkata", "Delhi", "Mumbai", "Kolkata",
            "Delhi", "Mumbai", "Kolkata", "Delhi",
            "Mumbai", "Kolkata", "Delhi", "Mumbai",
            "Kolkata", "Delhi", "Mumbai", "Kolkata"
        ],
        "Education": [
            "Graduate", "School", "Postgraduate", "Graduate",
            "Postgraduate", "School", "School", "Graduate",
            "Postgraduate", "School", "Graduate", "Postgraduate",
            "Graduate", "School", "Postgraduate", "Graduate"
        ]
    })

    X_train, X_test = train_test_split(
        data,
        test_size=0.25,
        random_state=42
    )

    print("ORIGINAL DATA")
    print("-------------")
    print(data.head())

    # One-Hot Encode City and Ordinal Encode Education
    encoder = ColumnTransformer(
        transformers=[
            (
                "city",
                OneHotEncoder(handle_unknown="ignore"),
                ["City"]
            ),
            (
                "education",
                OrdinalEncoder(
                    categories=[[
                        "School",
                        "Graduate",
                        "Postgraduate"
                    ]]
                ),
                ["Education"]
            )
        ]
    )

    # Fit on training data
    encoded_train = encoder.fit_transform(X_train)

    # Transform testing data
    encoded_test = encoder.transform(X_test)

    # Convert sparse arrays to regular arrays if necessary
    if hasattr(encoded_train, "toarray"):
        encoded_train = encoded_train.toarray()

    if hasattr(encoded_test, "toarray"):
        encoded_test = encoded_test.toarray()

    # Get generated feature names
    feature_names = encoder.get_feature_names_out()

    print("\nENCODED TRAINING DATA")
    print("---------------------")

    encoded_df = pd.DataFrame(
        encoded_train,
        columns=feature_names,
        index=X_train.index
    )

    print(encoded_df.head())

    print("\nFEATURE NAMES")
    print("-------------")
    print(feature_names)

    print("\nTraining samples:", len(encoded_train))
    print("Testing samples:", len(encoded_test))


if __name__ == "__main__":
    main()
