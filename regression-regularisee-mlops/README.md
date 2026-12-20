# Régression régularisée et mise en production

Prédiction de la progression du diabète un an après le diagnostic (jeu **Diabetes** de scikit-learn : 442 patients, 10 variables), puis passage du modèle à un service : suivi des expériences avec MLflow, API FastAPI, image Docker.

## Étapes

| Script | Rôle |
|---|---|
| `etape1_ols_regression.py` | Découpage 80/20, standardisation, moindres carrés ordinaires |
| `etape2_ridge_lasso.py` | Ridge et LASSO, choix de alpha par validation croisée à 10 plis |
| `etape3_mlflow_tracking.py` | Enregistrement des paramètres, métriques et du modèle dans MLflow |
| `etape4_packaging_deploiement.py` | Sauvegarde du modèle **et** du standardiseur, prédiction sur une donnée brute |
| `app.py` | API FastAPI : `POST /predict` attend les dix variables dans l'ordre du jeu |
| `pipeline.py` | Enchaîne les quatre étapes |

## Résultats

| Modèle | Alpha retenu | RMSE sur le test | R² sur le test |
|---|---|---|---|
| Moindres carrés ordinaires | | 53,85 | 0,45 |
| LASSO | 0,142 | **53,69** | **0,46** |

Ridge retient alpha = 55,9. LASSO annule un coefficient : il sélectionne les variables en plus de régulariser.

## Notions

- **Biais et variance.** Le biais vient d'hypothèses trop simples (sous-apprentissage), la variance d'une sensibilité excessive aux données d'entraînement (sur-apprentissage). La régularisation accepte un peu de biais pour réduire nettement la variance.
- **Ridge (L2)** réduit tous les coefficients sans les annuler ; elle aide face à la multicolinéarité. **LASSO (L1)** en annule certains.
- **Standardiseur.** Il est sauvegardé avec le modèle : en production, les données doivent subir exactement la même transformation qu'à l'entraînement.
- **Git, MLflow, Docker.** Le code est versionné, les expériences sont traçables, l'environnement d'exécution est le même partout.
- **Surveillance après mise en service.** Au-delà du RMSE : dérive des données d'entrée (*data drift*) et dégradation du modèle quand la réalité change (*concept drift*).

## API et image Docker

```bash
python regression-regularisee-mlops/scripts/pipeline.py        # produit modeles/*.pkl
cd regression-regularisee-mlops
docker build -t prediction-diabete .
docker run --rm -p 127.0.0.1:8000:8000 prediction-diabete
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
     -d '{"features": [0.038, 0.051, 0.062, 0.022, -0.044, -0.035, -0.043, -0.003, 0.020, -0.018]}'
```

Une requête qui ne contient pas exactement dix nombres est refusée (code 422). L'image tourne sous un utilisateur non privilégié.
