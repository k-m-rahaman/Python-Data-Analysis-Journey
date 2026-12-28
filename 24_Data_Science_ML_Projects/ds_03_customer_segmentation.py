import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_dataset():
    rng = np.random.default_rng(42)

    centers = [
        (30, 25),
        (35, 75),
        (85, 20),
        (90, 80)
    ]

    customers = []

    for income, spending in centers:
        group = np.column_stack([
            rng.normal(income, 9, 150),
            rng.normal(spending, 10, 150)
        ])

        customers.append(group)

    data = np.vstack(customers)

    data[:, 0] = np.clip(data[:, 0], 10, 150)
    data[:, 1] = np.clip(data[:, 1], 1, 100)

    return pd.DataFrame(
        data,
        columns=["annual_income", "spending_score"]
    )


def main():
    print("CUSTOMER SEGMENTATION")
    print("-" * 45)

    df = create_dataset()

    X = df[["annual_income", "spending_score"]]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    df["segment"] = model.fit_predict(X_scaled)

    # Convert cluster centres to original scale
    centers = scaler.inverse_transform(
        model.cluster_centers_
    )

    print("Clustering completed.")
    print("\nCustomer Count Per Segment:")

    print(df["segment"].value_counts().sort_index())

    print("\nCluster Centres:")
    print(pd.DataFrame(
        centers,
        columns=["annual_income", "spending_score"]
    ).round(2))

    # Save segmented dataset
    df.to_csv(
        OUTPUT_DIR / "customer_segments.csv",
        index=False
    )

    # Save trained components
    joblib.dump(
        {
            "scaler": scaler,
            "model": model
        },
        OUTPUT_DIR / "customer_segmentation_model.pkl"
    )

    # Visualize clusters
    plt.figure(figsize=(9, 6))

    plt.scatter(
        df["annual_income"],
        df["spending_score"],
        c=df["segment"],
        cmap="viridis",
        alpha=0.7
    )

    plt.scatter(
        centers[:, 0],
        centers[:, 1],
        marker="X",
        s=250,
        edgecolors="black",
        label="Cluster Centres"
    )

    plt.xlabel("Annual Income (thousands)")
    plt.ylabel("Spending Score")
    plt.title("Customer Segmentation using K-Means")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "customer_segmentation.png"
    )

    plt.close()

    print("\nSegmentation chart saved.")
    print("Project completed successfully.")


if __name__ == "__main__":
    main()