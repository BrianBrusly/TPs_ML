import numpy as np
from sklearn.linear_model import Ridge, RidgeCV, LassoCV
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error, r2_score

def run_regularization(X_train_scaled, X_test_scaled, y_train, y_test):
    print("\n--- Bias, Variance, and Regularization ---")
    
    # Task 1.3: Theory (Description in README)
    
    # Task 1.4: Ridge Regression
    alpha_initial = 1.0
    ridge_reg = Ridge(alpha=alpha_initial)
    ridge_reg.fit(X_train_scaled, y_train)
    
    scores_ridge = cross_val_score(ridge_reg, X_train_scaled, y_train, scoring='neg_root_mean_squared_error', cv=5)
    rmse_cv_ridge = -scores_ridge.mean()
    print(f"Ridge (alpha={alpha_initial}): RMSE CV = {rmse_cv_ridge:.2f}")

    # Task 1.6: Tuning with Cross-Validation
    # Ridge Tuning
    ridge_cv = RidgeCV(alphas=np.logspace(-3, 2, 100), cv=10)
    ridge_cv.fit(X_train_scaled, y_train)
    alpha_ridge = ridge_cv.alpha_
    print(f"Optimal Alpha for Ridge: {alpha_ridge:.4f}")

    # LASSO Tuning
    lasso_cv = LassoCV(alphas=np.logspace(-3, 0, 100), cv=10, max_iter=10000)
    lasso_cv.fit(X_train_scaled, y_train)
    alpha_lasso = lasso_cv.alpha_
    print(f"Optimal Alpha for LASSO: {alpha_lasso:.4f}")

    # Final LASSO Model (Sparsity analysis)
    print("\nFinal LASSO Coefficients (Sparsity analysis):")
    print(np.round(lasso_cv.coef_, 4))
    print(f"Number of zero coefficients: {np.sum(lasso_cv.coef_ == 0)}")
    
    # Evaluation on test set
    y_pred_lasso = lasso_cv.predict(X_test_scaled)
    rmse_lasso = np.sqrt(mean_squared_error(y_test, y_pred_lasso))
    r2_lasso = r2_score(y_test, y_pred_lasso)
    print(f"Final LASSO Test RMSE: {rmse_lasso:.2f}, R2: {r2_lasso:.2f}")

    return ridge_cv, lasso_cv

if __name__ == "__main__":
    pass
