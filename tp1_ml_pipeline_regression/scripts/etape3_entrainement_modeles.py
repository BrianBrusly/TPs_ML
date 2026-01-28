from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import pandas as pd

def train_models(X_train_scaled, y_train):
    print("\n--- Phase III : Building, Tuning & Deploying Models ---")

    # Tâche 3.1 : Entraîner LinearRegression et RandomForestRegressor
    # Modèle 1: Régression Linéaire
    lin_reg = LinearRegression()
    lin_reg.fit(X_train_scaled, y_train)

    # Modèle 2: Forêt Aléatoire
    forest_reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    forest_reg.fit(X_train_scaled, y_train)

    print("\nModèles entraînés.")
    
    # Tâche 3.2 : Avantages théoriques du Random Forest
    print("\nAvantages du Random Forest par rapport à la Régression Linéaire:")
    print("1. Capacité à capturer des relations non-linéaires complexes.")
    print("2. Robustesse aux valeurs aberrantes (outliers).")
    print("3. Moins sensible à la multicollinéarité entre les caractéristiques.")
    print("4. Fournit naturellement une mesure de l'importance des caractéristiques.")

    return lin_reg, forest_reg

if __name__ == "__main__":
    # This would normally be called with data from etape2
    pass
