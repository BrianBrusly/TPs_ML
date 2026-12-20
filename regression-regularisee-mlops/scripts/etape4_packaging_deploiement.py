from pathlib import Path

import joblib

MODELES = Path(__file__).resolve().parent.parent / "modeles"


def package_model(model, scaler, dossier=None):
    print("\n--- Phase II : sauvegarde du modèle et du standardiseur ---")

    # Tâche 2.1 : le standardiseur est sauvegardé avec le modèle, sans quoi
    # les données de production ne subiraient pas la même transformation.
    dossier = Path(dossier or MODELES)
    dossier.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, dossier / "scaler.pkl")
    joblib.dump(model, dossier / "lasso_model.pkl")
    print(f"Standardiseur et modèle LASSO sauvegardés dans {dossier.name}/.")


def predict_new_data(raw_data, dossier=None):
    """Reproduit la chaîne de prédiction de production : données brutes, standardisation, modèle."""
    dossier = Path(dossier or MODELES)
    loaded_scaler = joblib.load(dossier / "scaler.pkl")
    loaded_model = joblib.load(dossier / "lasso_model.pkl")

    if raw_data.ndim == 1:
        raw_data = raw_data.reshape(1, -1)

    scaled_data = loaded_scaler.transform(raw_data)
    return float(loaded_model.predict(scaled_data)[0])
