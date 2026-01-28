from etape1_preparation_donnees import prepare_customer_data
from etape2_kmeans_optimal import find_optimal_k
from etape3_gmm_dbscan import compare_advanced_clustering
from etape4_evaluation_visualisation import track_clustering_run

def main():
    print("==================================================")
    print("TP3: Clustering & Unsupervised - Customer Knowledge")
    print("==================================================")
    
    # Phase I: Data Preparation
    X_sim, X_scaled, scaler = prepare_customer_data()
    
    # Phase I: K-Means Optimization
    k_opt, labels, kmeans_final = find_optimal_k(X_scaled)
    
    # Phase II: Advanced Clustering (Moons)
    compare_advanced_clustering()
    
    # Phase III: MLOps Tracking
    track_clustering_run(X_scaled, 3, "KMeans_K3_Initial")
    track_clustering_run(X_scaled, 4, "KMeans_K4_Alternative")
    
    print("\n--- TP3 terminé avec succès ---")

if __name__ == "__main__":
    main()
