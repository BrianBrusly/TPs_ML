from etape1_ols_regression import run_ols
from etape2_ridge_lasso import run_regularization
from etape3_mlflow_tracking import run_mlflow_tracking
from etape4_packaging_deploiement import package_model, predict_new_data
import numpy as np

def main():
    print("==================================================")
    print("TP2: Advanced Regression & MLOps - Diabetes")
    print("==================================================")
    
    # Phase I: OLS
    X_train_scaled, X_test_scaled, y_train, y_test, scaler = run_ols()
    
    # Phase I: Regularization
    ridge_model, lasso_model = run_regularization(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Phase II: MLflow
    # Note: Assumes alpha_lasso is accessible or already part of lasso_model (LassoCV)
    run_mlflow_tracking(lasso_model, X_test_scaled, y_test, lasso_model.alpha_)
    
    # Phase II: Packaging
    package_model(lasso_model, scaler)
    
    # Test Prediction
    print("\n--- Test de prédiction en production (simulé) ---")
    example_input = X_test_scaled[0] # Note: this is already scaled, but the function handles raw.
                                      # Usually we'd pass raw data to simulate production.
    # For simulation, let's assume we have the original data (not scaled)
    # We can get it back or just use a raw point from load_diabetes
    from sklearn.datasets import load_diabetes
    X_raw, _ = load_diabetes(return_X_y=True)
    example_raw = X_raw[0]
    
    pred = predict_new_data(example_raw, model_path='../models/lasso_model.pkl', scaler_path='../models/scaler.pkl')
    print(f"Prédiction pour l'exemple raw 0: {pred:.2f}")

    print("\n--- TP2 terminé avec succès ---")

if __name__ == "__main__":
    main()
