import matplotlib

matplotlib.use("Agg")  # figures enregistrées dans figures/, sans fenêtre

from etape1_preparation_donnees import prepare_customer_data
from etape2_kmeans_optimal import find_optimal_k
from etape3_gmm_dbscan import compare_advanced_clustering
from etape4_evaluation_visualisation import track_clustering_run

def main():
    print("==================================================")
    print("Segmentation non supervisée : clients et formes non globulaires")
    print("==================================================")
    
    # Phase I : préparation des données
    X_sim, X_scaled, scaler = prepare_customer_data()
    
    # Phase I : choix de K
    k_opt, labels, kmeans_final = find_optimal_k(X_scaled)
    
    # Phase II : GMM et DBSCAN
    compare_advanced_clustering()
    
    # Phase III : suivi MLflow
    track_clustering_run(X_scaled, 3, "KMeans_K3")
    track_clustering_run(X_scaled, 4, "KMeans_K4")
    
    print("\n--- Pipeline de segmentation terminé ---")

if __name__ == "__main__":
    main()
