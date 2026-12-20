from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

FIGURES = Path(__file__).resolve().parent.parent / "figures"

def find_optimal_k(X_scaled):
    print("\n--- Choix de K et évaluation de K-Means ---")
    
    # Tâche 1.2 : choix de K par la méthode du coude
    inertia = []
    K_range = range(1, 11)
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertia.append(kmeans.inertia_)
        
    plt.figure(figsize=(8, 5))
    plt.plot(K_range, inertia, 'bo-')
    plt.title("Méthode du coude : inertie selon K")
    plt.xlabel("Nombre de groupes (K)")
    plt.ylabel("Inertie")
    FIGURES.mkdir(exist_ok=True)
    plt.savefig(FIGURES / "methode_du_coude.png")
    if matplotlib.get_backend().lower() != "agg":  # carnet ou fenêtre
        plt.show()
    plt.close()
    
    # Tâche 1.3 : évaluation par l'indice de silhouette
    # K = 4 retenu d'après le coude ; le suivi MLflow compare K = 3 et K = 4
    K_optimal = 4 
    kmeans_final = KMeans(n_clusters=K_optimal, random_state=42, n_init=10)
    labels = kmeans_final.fit_predict(X_scaled)
    
    silhouette_avg = silhouette_score(X_scaled, labels)
    print(f"\nNombre de groupes retenu : {K_optimal}")
    print(f"Indice de silhouette pour K = {K_optimal} : {silhouette_avg:.4f}")
    
    print("\nSignification de l'indice de silhouette :")
    print("Il mesure la similitude d'un objet à son propre groupe (cohésion) par rapport aux autres groupes (séparation). Une valeur proche de 1 indique des groupes bien séparés.")

    return K_optimal, labels, kmeans_final

if __name__ == "__main__":
    pass
