from sklearn.datasets import load_diabetes

from etape1_ols_regression import run_ols
from etape2_ridge_lasso import run_regularization
from etape3_mlflow_tracking import run_mlflow_tracking
from etape4_packaging_deploiement import package_model, predict_new_data


def main():
    print("==================================================")
    print("Régression régularisée et MLOps : jeu Diabetes")
    print("==================================================")

    # Phase I : moindres carrés ordinaires
    X_train_scaled, X_test_scaled, y_train, y_test, scaler = run_ols()

    # Phase I : régularisation
    ridge_model, lasso_model = run_regularization(X_train_scaled, X_test_scaled, y_train, y_test)

    # Phase II : suivi MLflow
    run_mlflow_tracking(lasso_model, X_test_scaled, y_test, lasso_model.alpha_)

    # Phase II : sauvegarde
    package_model(lasso_model, scaler)

    # Prédiction sur une donnée brute, comme en production
    print("\n--- Prédiction sur une donnée brute ---")
    X_raw, _ = load_diabetes(return_X_y=True)
    pred = predict_new_data(X_raw[0])
    print(f"Prédiction pour le premier patient du jeu brut : {pred:.2f}")

    print("\n--- Pipeline de régression régularisée terminé ---")


if __name__ == "__main__":
    main()
