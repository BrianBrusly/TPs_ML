from sklearn.mixture import GaussianMixture
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

FIGURES = Path(__file__).resolve().parent.parent / "figures"

def compare_advanced_clustering():
    print("\n--- Phase II : GMM, DBSCAN et comparaison critique ---")
    
    # Tâche 2.1 : GMM comparé à K-Means sur des données non globulaires
    X_moons, y_moons = make_moons(n_samples=200, noise=0.05, random_state=42)
    X_moons_scaled = StandardScaler().fit_transform(X_moons)

    # K-Means
    kmeans_moons = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels_kmeans = kmeans_moons.fit_predict(X_moons_scaled)

    # Mélange gaussien
    gmm = GaussianMixture(n_components=2, random_state=42)
    labels_gmm = gmm.fit_predict(X_moons_scaled)

    # Visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.scatter(X_moons_scaled[:, 0], X_moons_scaled[:, 1], c=labels_kmeans, cmap='viridis')
    ax1.set_title("K-Means : limité aux formes globulaires")
    
    ax2.scatter(X_moons_scaled[:, 0], X_moons_scaled[:, 1], c=labels_gmm, cmap='viridis')
    ax2.set_title("Mélange gaussien (GMM)")
    
    FIGURES.mkdir(exist_ok=True)
    plt.savefig(FIGURES / "kmeans_et_gmm_lunes.png")
    if matplotlib.get_backend().lower() != "agg":  # carnet ou fenêtre
        plt.show()
    plt.close()

    # Tâche 2.2 : DBSCAN
    # eps : rayon du voisinage ; min_samples : nombre de voisins pour qu'un point soit central
    dbscan = DBSCAN(eps=0.3, min_samples=5)
    labels_dbscan = dbscan.fit_predict(X_moons_scaled)
    
    num_clusters = len(set(labels_dbscan)) - (1 if -1 in labels_dbscan else 0)
    num_noise = np.sum(labels_dbscan == -1)
    
    print(f"\nDBSCAN : {num_clusters} groupes trouvés")
    print(f"Points de bruit (étiquette -1) : {num_noise}")
    
    plt.figure(figsize=(8, 5))
    plt.scatter(X_moons_scaled[:, 0], X_moons_scaled[:, 1], c=labels_dbscan, cmap='plasma')
    plt.title(f"DBSCAN : {num_clusters} groupes")
    plt.savefig(FIGURES / "dbscan_lunes.png")
    if matplotlib.get_backend().lower() != "agg":  # carnet ou fenêtre
        plt.show()
    plt.close()

    return X_moons_scaled, labels_dbscan

if __name__ == "__main__":
    compare_advanced_clustering()
