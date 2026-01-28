import mlflow
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib
import os

def track_clustering_run(X_data, k, run_name):
    print(f"\nTracking K-Means with K={k} in MLflow...")
    
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_data)
    
    # Calculate metrics
    score_silhouette = silhouette_score(X_data, labels)
    inertia_value = kmeans.inertia_
    
    try:
        mlflow.set_experiment("TP3_Clustering_Experiments")
        with mlflow.start_run(run_name=run_name):
            # 1. Logging Hyperparameters
            mlflow.log_param("K", k)
            mlflow.log_param("Algorithm", "KMeans")
            
            # 2. Logging Metrics
            mlflow.log_metric("Inertia", inertia_value)
            mlflow.log_metric("Silhouette_Score", score_silhouette)
            
            # 3. Logging Artifact (Model)
            os.makedirs('../models', exist_ok=True)
            model_path = f"../models/kmeans_k{k}.pkl"
            joblib.dump(kmeans, model_path)
            mlflow.log_artifact(model_path)
            
            print(f"MLflow Run '{run_name}' finished.")
    except Exception as e:
        print(f"MLflow tracking failed (check if server is running): {e}")

if __name__ == "__main__":
    pass
