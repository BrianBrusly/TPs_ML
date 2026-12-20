import importlib

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_diabetes

from etape1_ols_regression import run_ols
from etape2_ridge_lasso import run_regularization
from etape4_packaging_deploiement import package_model, predict_new_data


@pytest.fixture(scope="module")
def modeles(tmp_path_factory):
    X_train, X_test, y_train, y_test, scaler = run_ols()
    ridge, lasso = run_regularization(X_train, X_test, y_train, y_test)
    dossier = tmp_path_factory.mktemp("modeles")
    package_model(lasso, scaler, dossier)
    return lasso, scaler, X_test, y_test, dossier


def test_lasso_annule_des_coefficients_et_generalise(modeles):
    lasso, _, X_test, y_test, _ = modeles
    assert np.sum(lasso.coef_ == 0) >= 1
    assert lasso.score(X_test, y_test) > 0.4


def test_prediction_sur_donnee_brute(modeles):
    lasso, scaler, _, _, dossier = modeles
    X_raw, _ = load_diabetes(return_X_y=True)
    attendu = lasso.predict(scaler.transform(X_raw[:1]))[0]
    assert predict_new_data(X_raw[0], dossier) == pytest.approx(attendu)


def test_api(modeles, monkeypatch):
    *_, dossier = modeles
    monkeypatch.setenv("DOSSIER_MODELES", str(dossier))
    import app as module_app

    client = TestClient(importlib.reload(module_app).app)
    X_raw, _ = load_diabetes(return_X_y=True)

    reponse = client.post("/predict", json={"features": X_raw[0].tolist()})
    assert reponse.status_code == 200
    assert isinstance(reponse.json()["prediction"], float)

    # Trois valeurs au lieu de dix : la requête est refusée avant le modèle.
    assert client.post("/predict", json={"features": [1, 2, 3]}).status_code == 422
