import mlflow
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

def log_model_results(model_name, params, metrics, model):
    """Logs the results of a model in MLflow."""
    try:
        with mlflow.start_run(run_name=model_name):
            # Hyperparameter Logging
            mlflow.log_params(params)
            # Metric Logging
            mlflow.log_metrics(metrics)
            # Model Logging
            mlflow.sklearn.log_model(model, "model")
            print(f"MLflow Run '{model_name}' logged.")
    except Exception as e:
        print(f"Failed to log to MLflow (is the server running?): {e}")

def run_mlflow_tracking(lasso_model, X_test_scaled, y_test, alpha_lasso):
    print("\n--- Phase II: MLOps: From Modeling to Production ---")
    
    # Task 2.3: Tracking
    try:
        mlflow.set_experiment("TP_Advanced_Regression")
        
        lasso_params = {"alpha": alpha_lasso, "solver": "cd", "penalty": "l1"}
        y_pred_lasso = lasso_model.predict(X_test_scaled)
        rmse_lasso = np.sqrt(mean_squared_error(y_test, y_pred_lasso))
        lasso_metrics = {"test_rmse": rmse_lasso, "test_r2": r2_score(y_test, y_pred_lasso)}
        
        log_model_results("LASSO_Optimal", lasso_params, lasso_metrics, lasso_model)
    except Exception as e:
        print(f"MLflow error: {e}")

if __name__ == "__main__":
    pass
