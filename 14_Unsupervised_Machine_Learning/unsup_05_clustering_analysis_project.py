
# Complete Clustering Analysis Project

import numpy as np

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

from sklearn.cluster import (
    KMeans,
    AgglomerativeClustering,
    DBSCAN
)

from sklearn.metrics import silhouette_score


def evaluate_clustering(name, labels, X_scaled):

    # Exclude noise points from DBSCAN evaluation
    if name == "DBSCAN":
        valid_points = labels != -1
        valid_labels = labels[valid_points]
        valid_data = X_scaled[valid_points]
        noise_count = np.sum(labels == -1)
    else:
        valid_labels = labels
        valid_data = X_scaled
        noise_count = 0

    cluster_count = len(np.unique(valid_labels))

    # Calculate silhouette score when possible
    if 2 <= cluster_count < len(valid_labels):
        score = silhouette_score(
            valid_data,
            valid_labels
        )
    else:
        score = None

    return cluster_count, noise_count, score


def main():

    # Generate sample dataset
    X, _ = make_blobs(
        n_samples=500,
        centers=[
            (-5, -5),
            (-5, 5),
            (5, -5),
            (5, 5)
        ],
        cluster_std=0.65,
        random_state=42
    )

    # Add random noise points
    rng = np.random.default_rng(42)

    noise = rng.uniform(
        low=-12,
        high=12,
        size=(20, 2)
    )

    X = np.vstack([X, noise])

    # Scale dataset
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Define clustering algorithms
    models = {
        "K-Means": KMeans(
            n_clusters=4,
            random_state=42,
            n_init=10
        ),

        "Hierarchical": AgglomerativeClustering(
            n_clusters=4,
            linkage="ward"
        ),

        "DBSCAN": DBSCAN(
            eps=0.35,
            min_samples=5
        )
    }

    print("CLUSTERING ANALYSIS PROJECT")
    print("--------------------------")

    print("Total data points:", len(X))
    print("Algorithms:", len(models))

    print("\nMODEL COMPARISON")
    print("----------------")

    print(
        f"{'Algorithm':<18}"
        f"{'Clusters':<12}"
        f"{'Noise':<10}"
        f"{'Silhouette':<12}"
    )

    print("-" * 52)

    results = []

    for name, model in models.items():

        labels = model.fit_predict(X_scaled)

        cluster_count, noise_count, score = evaluate_clustering(
            name,
            labels,
            X_scaled
        )

        results.append((name, cluster_count, noise_count, score))

        score_text = f"{score:.3f}" if score is not None else "N/A"

        print(
            f"{name:<18}"
            f"{cluster_count:<12}"
            f"{noise_count:<10}"
            f"{score_text:<12}"
        )

    print("\nPROJECT SUMMARY")
    print("---------------")

    print("K-Means: Divides data into a fixed number of clusters.")
    print("Hierarchical: Builds clusters using a bottom-up approach.")
    print("DBSCAN: Finds dense groups and identifies noise points.")


if __name__ == "__main__":
    main()
