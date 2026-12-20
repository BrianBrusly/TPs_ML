import numpy as np

from etape2_preprocessing_features import prepare_data


def test_variables_derivees_et_standardisation():
    X_train, X_test, y_train, y_test = prepare_data()

    for colonne in ("RoomsPerHousehold", "BedroomsPerRoom", "PopulationPerHousehold"):
        assert colonne in X_train.columns
    assert X_train.shape[1] == 11

    # 80 % pour l'entraînement, 20 % pour le test
    total = len(X_train) + len(X_test)
    assert abs(len(X_test) / total - 0.2) < 0.001

    # Le standardiseur est ajusté sur l'entraînement seulement :
    # moyenne nulle et écart-type unitaire sur l'entraînement, pas exactement sur le test.
    assert np.allclose(X_train.mean(), 0, atol=1e-9)
    assert np.allclose(X_train.std(ddof=0), 1, atol=1e-9)
    assert not np.allclose(X_test.mean(), 0, atol=1e-9)
