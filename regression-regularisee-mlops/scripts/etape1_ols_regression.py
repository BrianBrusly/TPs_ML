import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def run_ols():
    print("--- Phase I : régression linéaire et compromis biais-variance ---")
    
    # Tâche 1.1 : chargement du jeu de données
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Standardisation, ajustée sur l'entraînement seulement
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Tâche 1.2 : moindres carrés ordinaires
    ols_reg = LinearRegression()
    ols_reg.fit(X_train_scaled, y_train)
    y_pred_ols = ols_reg.predict(X_test_scaled)

    # Évaluation
    rmse_ols = np.sqrt(mean_squared_error(y_test, y_pred_ols))
    r2_ols = r2_score(y_test, y_pred_ols)

    print(f"OLS : RMSE = {rmse_ols:.2f}, R2 = {r2_ols:.2f}")
    print("Coefficients OLS :", np.round(ols_reg.coef_, 2))

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

if __name__ == "__main__":
    run_ols()
