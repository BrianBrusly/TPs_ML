from pathlib import Path

import joblib
import mlflow
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

MODELES = Path(__file__).resolve().parent.parent / "modeles"
EXPERIENCE = "segmentation"


def track_clustering_run(X_data, k, run_name):
    print(f"\nSuivi MLflow de K-Means avec K = {k}")

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_data)

    score_silhouette = silhouette_score(X_data, labels)
    inertia_value = kmeans.inertia_

    mlflow.set_experiment(EXPERIENCE)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("K", k)
        mlflow.log_param("Algorithm", "KMeans")
        mlflow.log_metric("Inertia", inertia_value)
        mlflow.log_metric("Silhouette_Score", score_silhouette)

        MODELES.mkdir(exist_ok=True)
        model_path = MODELES / f"kmeans_k{k}.pkl"
        joblib.dump(kmeans, model_path)
        mlflow.log_artifact(str(model_path))

    print(f"Exécution MLflow « {run_name} » : silhouette = {score_silhouette:.4f}, inertie = {inertia_value:.2f}")
    return score_silhouette, inertia_value
