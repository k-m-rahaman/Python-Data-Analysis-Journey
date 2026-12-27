import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_dataset():
    rng = np.random.default_rng(42)
    n_samples = 1000

    area = rng.integers(600, 2500, n_samples)
    bedrooms = rng.integers(1, 6, n_samples)
    bathrooms = rng.integers(1, 4, n_samples)
    age = rng.integers(0, 40, n_samples)
    distance = rng.uniform(0.5, 25, n_samples)
    location_score = rng.integers(1, 11, n_samples)

    noise = rng.normal(0, 25000, n_samples)

    price = (
        35000
        + area * 115
        + bedrooms * 12000
        + bathrooms * 18000
        - age * 900
        - distance * 2200
        + location_score * 8500
        + noise
    )

    return pd.DataFrame({
        "area_sqft": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age_years": age,
        "distance_to_city_km": distance,
        "location_score": location_score,
        "price": price
    })


def main():
    print("HOUSE PRICE PREDICTION")
    print("-" * 45)

    df = create_dataset()

    df.to_csv(
        OUTPUT_DIR / "house_prices.csv",
        index=False
    )

    X = df.drop(columns=["price"])
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=250,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("Training completed.")
    print("Mean Absolute Error:", round(mae, 2))
    print("Root Mean Squared Error:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    # Save predictions
    results = pd.DataFrame({
        "actual_price": y_test.values,
        "predicted_price": predictions
    })

    results.to_csv(
        OUTPUT_DIR / "house_price_predictions.csv",
        index=False
    )

    # Save trained model
    joblib.dump(
        model,
        OUTPUT_DIR / "house_price_model.pkl"
    )

    # Visualize predictions
    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.6
    )

    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Actual vs Predicted House Prices")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "house_price_prediction.png"
    )

    plt.close()

    # Predict a new house
    new_house = pd.DataFrame([{
        "area_sqft": 1500,
        "bedrooms": 3,
        "bathrooms": 2,
        "age_years": 8,
        "distance_to_city_km": 5.0,
        "location_score": 8
    }])

    predicted_price = model.predict(new_house)[0]

    print("\nNew House Predicted Price:")
    print(round(predicted_price, 2))

    print("\nProject completed successfully.")


if __name__ == "__main__":
    main()