import mlflow
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

EXPERIENCE = "regression-regularisee"


def log_model_results(model_name, params, metrics, model):
    """Enregistre paramètres, métriques et modèle dans une exécution MLflow."""
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model")
    print(f"Exécution MLflow « {model_name} » enregistrée.")


def run_mlflow_tracking(lasso_model, X_test_scaled, y_test, alpha_lasso):
    print("\n--- Phase II : suivi des expériences avec MLflow ---")

    # Tâche 2.3 : suivi. Sans MLFLOW_TRACKING_URI, MLflow écrit dans mlflow.db (dossier courant).
    mlflow.set_experiment(EXPERIENCE)

    lasso_params = {"alpha": alpha_lasso, "solver": "cd", "penalty": "l1"}
    y_pred_lasso = lasso_model.predict(X_test_scaled)
    rmse_lasso = np.sqrt(mean_squared_error(y_test, y_pred_lasso))
    lasso_metrics = {"test_rmse": rmse_lasso, "test_r2": r2_score(y_test, y_pred_lasso)}

    log_model_results("LASSO_optimal", lasso_params, lasso_metrics, lasso_model)
