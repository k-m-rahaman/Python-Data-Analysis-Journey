
# Hierarchical Clustering

import numpy as np

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


def main():
    # Generate sample dataset
    X, _ = make_blobs(
        n_samples=300,
        centers=4,
        cluster_std=0.8,
        random_state=42
    )

    # Scale the dataset
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Create Agglomerative Clustering model
    model = AgglomerativeClustering(
        n_clusters=4,
        linkage="ward"
    )

    # Perform clustering
    labels = model.fit_predict(X_scaled)

    print("HIERARCHICAL CLUSTERING")
    print("-----------------------")

    print("Total data points:", len(X))
    print("Number of clusters:", len(set(labels)))

    print("\nCLUSTER DISTRIBUTION")
    print("--------------------")

    for cluster in np.unique(labels):
        count = np.sum(labels == cluster)
        print(f"Cluster {cluster}: {count} data points")

    # Evaluate clustering
    score = silhouette_score(X_scaled, labels)

    print("\nMODEL EVALUATION")
    print("----------------")
    print("Silhouette Score:", round(score, 3))


if __name__ == "__main__":
    main()
