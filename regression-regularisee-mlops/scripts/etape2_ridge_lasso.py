import numpy as np
from sklearn.linear_model import Ridge, RidgeCV, LassoCV
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error, r2_score

def run_regularization(X_train_scaled, X_test_scaled, y_train, y_test):
    print("\n--- Régularisation : Ridge et LASSO ---")
    
    # Tâche 1.4 : régression Ridge
    alpha_initial = 1.0
    ridge_reg = Ridge(alpha=alpha_initial)
    ridge_reg.fit(X_train_scaled, y_train)
    
    scores_ridge = cross_val_score(ridge_reg, X_train_scaled, y_train, scoring='neg_root_mean_squared_error', cv=5)
    rmse_cv_ridge = -scores_ridge.mean()
    print(f"Ridge (alpha = {alpha_initial}) : RMSE en validation croisée = {rmse_cv_ridge:.2f}")

    # Tâche 1.6 : choix de alpha par validation croisée
    # Ridge
    ridge_cv = RidgeCV(alphas=np.logspace(-3, 2, 100), cv=10)
    ridge_cv.fit(X_train_scaled, y_train)
    alpha_ridge = ridge_cv.alpha_
    print(f"Alpha optimal pour Ridge : {alpha_ridge:.4f}")

    # LASSO
    lasso_cv = LassoCV(alphas=np.logspace(-3, 0, 100), cv=10, max_iter=10000)
    lasso_cv.fit(X_train_scaled, y_train)
    alpha_lasso = lasso_cv.alpha_
    print(f"Alpha optimal pour LASSO : {alpha_lasso:.4f}")

    # Modèle LASSO final : coefficients annulés
    print("\nCoefficients LASSO :")
    print(np.round(lasso_cv.coef_, 4))
    print(f"Coefficients nuls : {np.sum(lasso_cv.coef_ == 0)}")
    
    # Évaluation sur l'ensemble de test
    y_pred_lasso = lasso_cv.predict(X_test_scaled)
    rmse_lasso = np.sqrt(mean_squared_error(y_test, y_pred_lasso))
    r2_lasso = r2_score(y_test, y_pred_lasso)
    print(f"LASSO sur le test : RMSE = {rmse_lasso:.2f}, R2 = {r2_lasso:.2f}")

    return ridge_cv, lasso_cv
