import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error
import joblib
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent.parent
FIGURES = DOSSIER / "figures"
MODELES = DOSSIER / "modeles"

def evaluate_and_deploy(lin_reg, forest_reg, X_test_scaled, y_test, feature_names):
    print("\n--- Phase IV : évaluation et sauvegarde ---")
    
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
    FIGURES.mkdir(exist_ok=True)
    plt.savefig(FIGURES / "importance_variables.png")
    if matplotlib.get_backend().lower() != "agg":  # carnet ou fenêtre
        plt.show()
    plt.close()
    
    print("\nTop 5 des caractéristiques les plus importantes:")
    for i in range(5):
        print(f"{i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")

    # Tâche 3.5 : Sauvegarde (Déploiement)
    MODELES.mkdir(exist_ok=True)
    chemin = MODELES / "foret_aleatoire.pkl"
    joblib.dump(forest_reg, chemin, compress=3)
    print(f"\nModèle sauvegardé : {chemin.relative_to(DOSSIER)}")

    # Test de chargement
    loaded_model = joblib.load(chemin)
    test_pred = loaded_model.predict(X_test_scaled.iloc[[0]])
    print(f"Prédiction du modèle rechargé sur le premier exemple de test : {test_pred[0]:.4f}")
