# Apprentissage automatique : régression, régularisation, segmentation

Trois chaînes complètes avec scikit-learn, de l'exploration des données au modèle sauvegardé et suivi, réalisées dans le cadre du cours d'apprentissage automatique de l'École nationale supérieure polytechnique de Yaoundé (2025-2026).

| Partie | Données | Méthodes | Vers la production |
|---|---|---|---|
| [Régression immobilière](regression-immobilier/) | California Housing | Variables dérivées, régression linéaire, forêt aléatoire | Modèle sauvegardé et rechargé |
| [Régression régularisée](regression-regularisee-mlops/) | Diabetes | Moindres carrés, Ridge, LASSO, validation croisée | Suivi MLflow, API FastAPI, image Docker |
| [Segmentation](segmentation-non-supervisee/) | Clients simulés, deux lunes | K-Means, mélanges gaussiens, DBSCAN, silhouette | Suivi MLflow |

Chaque partie a son README : étapes, résultats mesurés, figures et notions.

## Lancer

Python 3.11 ou plus récent.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python regression-immobilier/scripts/pipeline.py
python regression-regularisee-mlops/scripts/pipeline.py
python segmentation-non-supervisee/scripts/pipeline.py
pytest

mlflow ui --backend-store-uri sqlite:///mlflow.db   # expériences, sur http://127.0.0.1:5000
```

Les jeux California Housing et Diabetes sont fournis par scikit-learn ; le premier est téléchargé au premier lancement. Les figures sont écrites dans `figures/`, les modèles dans `modeles/` (non versionnés), le suivi MLflow dans `mlflow.db` à la racine.

## Vérification

À chaque envoi, GitHub Actions exécute les tests, les trois chaînes, puis construit l'image Docker de l'API et l'interroge.
