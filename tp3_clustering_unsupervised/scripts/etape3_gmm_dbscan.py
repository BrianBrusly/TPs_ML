from sklearn.mixture import GaussianMixture
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np

def compare_advanced_clustering():
    print("\n--- Phase II: Advanced Clustering and Critical Comparison ---")
    
    # Task 2.1: GMM and Comparison
    X_moons, y_moons = make_moons(n_samples=200, noise=0.05, random_state=42)
    X_moons_scaled = StandardScaler().fit_transform(X_moons)

    # K-Means on Moons
    kmeans_moons = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels_kmeans = kmeans_moons.fit_predict(X_moons_scaled)

    # GMM on Moons
    gmm = GaussianMixture(n_components=2, random_state=42)
    labels_gmm = gmm.fit_predict(X_moons_scaled)

    # Visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.scatter(X_moons_scaled[:, 0], X_moons_scaled[:, 1], c=labels_kmeans, cmap='viridis')
    ax1.set_title("K-Means sur Moons (Limité aux formes globulaires)")
    
    ax2.scatter(X_moons_scaled[:, 0], X_moons_scaled[:, 1], c=labels_gmm, cmap='viridis')
    ax2.set_title("GMM sur Moons")
    
    plt.savefig('../plots/kmeans_vs_gmm_moons.png')
    plt.show()

    # Task 2.2: DBSCAN
    # Hyperparameters: eps is the radius, min_samples is the minimum points to form a core point
    dbscan = DBSCAN(eps=0.3, min_samples=5)
    labels_dbscan = dbscan.fit_predict(X_moons_scaled)
    
    num_clusters = len(set(labels_dbscan)) - (1 if -1 in labels_dbscan else 0)
    num_noise = np.sum(labels_dbscan == -1)
    
    print(f"\nDBSCAN: Nombre de clusters trouvés: {num_clusters}")
    print(f"Nombre de points de bruit (label -1): {num_noise}")
    
    plt.figure(figsize=(8, 5))
    plt.scatter(X_moons_scaled[:, 0], X_moons_scaled[:, 1], c=labels_dbscan, cmap='plasma')
    plt.title(f"DBSCAN sur Moons (Clusters: {num_clusters})")
    plt.savefig('../plots/dbscan_moons.png')
    plt.show()

    return X_moons_scaled, labels_dbscan

if __name__ == "__main__":
    compare_advanced_clustering()
