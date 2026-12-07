
# DBSCAN Clustering

import numpy as np

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score


def main():
    # Generate sample dataset
    X, _ = make_moons(
        n_samples=500,
        noise=0.07,
        random_state=42
    )

    # Scale the dataset
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Create DBSCAN model
    model = DBSCAN(
        eps=0.25,
        min_samples=5
    )

    # Perform clustering
    labels = model.fit_predict(X_scaled)

    # Count clusters and noise points
    unique_labels = set(labels)
    cluster_count = len(unique_labels - {-1})
    noise_count = np.sum(labels == -1)

    print("DBSCAN CLUSTERING")
    print("-----------------")

    print("Total data points:", len(X))
    print("Number of clusters:", cluster_count)
    print("Noise points:", noise_count)

    print("\nCLUSTER DISTRIBUTION")
    print("--------------------")

    for cluster in sorted(unique_labels):
        if cluster == -1:
            continue

        count = np.sum(labels == cluster)
        print(f"Cluster {cluster}: {count} data points")

    # Calculate silhouette score without noise points
    non_noise = labels != -1
    valid_labels = labels[non_noise]

    print("\nMODEL EVALUATION")
    print("----------------")

    if 2 <= len(np.unique(valid_labels)) < len(valid_labels):
        score = silhouette_score(
            X_scaled[non_noise],
            valid_labels
        )
        print("Silhouette Score:", round(score, 3))
    else:
        print("Silhouette Score cannot be calculated for these clusters.")


if __name__ == "__main__":
    main()
