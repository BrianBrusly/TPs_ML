from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

def find_optimal_k(X_scaled):
    print("\n--- K-Means Optimization and Evaluation ---")
    
    # Task 1.2: Choosing K (Elbow Method)
    inertia = []
    K_range = range(1, 11)
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertia.append(kmeans.inertia_)
        
    plt.figure(figsize=(8, 5))
    plt.plot(K_range, inertia, 'bo-')
    plt.title("Méthode du coude (Elbow Method) pour l'Inertie")
    plt.xlabel("Nombre de Clusters (K)")
    plt.ylabel("Inertie")
    plt.savefig('../plots/elbow_method.png')
    plt.show()
    
    # Task 1.3: Silhouette Evaluation
    # Based on the simulation data, K=4 or K=5 might be optimal
    K_optimal = 4 
    kmeans_final = KMeans(n_clusters=K_optimal, random_state=42, n_init=10)
    labels = kmeans_final.fit_predict(X_scaled)
    
    silhouette_avg = silhouette_score(X_scaled, labels)
    print(f"\nNombre de clusters choisi (K_optimal): {K_optimal}")
    print(f"Coefficient de Silhouette pour K={K_optimal}: {silhouette_avg:.4f}")
    
    print("\nSignification de l'indice de Silhouette:")
    print("Il mesure la similitude d'un objet à son propre cluster (cohésion) par rapport aux autres clusters (séparation). Une valeur proche de 1 indique un bon clustering.")

    return K_optimal, labels, kmeans_final

if __name__ == "__main__":
    pass
