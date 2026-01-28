import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error
import joblib
import os

def evaluate_and_deploy(lin_reg, forest_reg, X_test_scaled, y_test, feature_names):
    print("\n--- Évaluation et Déploiement ---")
    
    # Tâche 3.3 : Évaluation MSE et RMSE
    y_pred_lin = lin_reg.predict(X_test_scaled)
    y_pred_forest = forest_reg.predict(X_test_scaled)

    mse_lin = mean_squared_error(y_test, y_pred_lin)
    rmse_lin = np.sqrt(mse_lin)

    mse_forest = mean_squared_error(y_test, y_pred_forest)
    rmse_forest = np.sqrt(mse_forest)

    print(f"\n[Régression Linéaire] RMSE: {rmse_lin:.4f}")
    print(f"[Forêt Aléatoire] RMSE: {rmse_forest:.4f}")
    
    best_model = "Forêt Aléatoire" if rmse_forest < rmse_lin else "Régression Linéaire"
    print(f"\nLe meilleur modèle est : {best_model}")

    # Tâche 3.4 : Importance des caractéristiques
    importances = forest_reg.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title("Importance des caractéristiques (Random Forest)")
    plt.bar(range(len(importances)), importances[indices], align="center")
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    plt.savefig('../plots/feature_importance.png')
    plt.show()
    
    print("\nTop 5 des caractéristiques les plus importantes:")
    for i in range(5):
        print(f"{i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")

    # Tâche 3.5 : Sauvegarde (Déploiement)
    os.makedirs('../models', exist_ok=True)
    joblib.dump(forest_reg, '../models/random_forest_regressor.pkl')
    print("\nModèle 'random_forest_regressor.pkl' sauvegardé dans ../models/.")

    # Test de chargement
    loaded_model = joblib.load('../models/random_forest_regressor.pkl')
    test_pred = loaded_model.predict(X_test_scaled.iloc[[0]])
    print(f"Test de prédiction sur le premier élément du test: {test_pred[0]:.4f}")

if __name__ == "__main__":
    pass
