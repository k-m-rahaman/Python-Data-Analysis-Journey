
# Handling Missing Values

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer


def main():
    # Create a sample dataset
    data = pd.DataFrame({
        "Age": [
            22, 25, np.nan, 35, 28, np.nan, 40, 31,
            29, 45, 33, np.nan, 26, 38, 41, 24
        ],
        "Salary": [
            25000, 30000, np.nan, 55000, 40000, 48000,
            70000, np.nan, 39000, 85000, 52000, 61000,
            np.nan, 72000, 78000, 28000
        ]
    })

    print("ORIGINAL DATASET")
    print("----------------")
    print(data)

    print("\nMISSING VALUES")
    print("--------------")
    print(data.isnull().sum())

    # Split data before fitting the imputer
    train_data, test_data = train_test_split(
        data,
        test_size=0.25,
        random_state=42
    )

    # Replace missing values using the median
    imputer = SimpleImputer(strategy="median")

    train_filled = pd.DataFrame(
        imputer.fit_transform(train_data),
        columns=data.columns,
        index=train_data.index
    )

    test_filled = pd.DataFrame(
        imputer.transform(test_data),
        columns=data.columns,
        index=test_data.index
    )

    print("\nIMPUTED TRAINING DATA")
    print("---------------------")
    print(train_filled.head())

    print("\nIMPUTED TESTING DATA")
    print("--------------------")
    print(test_filled.head())

    print("\nREMAINING MISSING VALUES")
    print("------------------------")
    print(train_filled.isnull().sum())


if __name__ == "__main__":
    main()
