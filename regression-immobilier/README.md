# Régression : prix médian des logements en Californie

Chaîne complète d'apprentissage supervisé sur le jeu **California Housing** (20 640 districts, 8 variables) : exploration, variables dérivées, standardisation, comparaison d'un modèle linéaire et d'un modèle non linéaire, sauvegarde du meilleur modèle.

## Étapes

| Script | Rôle |
|---|---|
| `etape1_chargement_exploration.py` | Chargement, statistiques, valeurs manquantes, distribution de la cible, corrélations |
| `etape2_preprocessing_features.py` | Trois ratios dérivés (`RoomsPerHousehold`, `BedroomsPerRoom`, `PopulationPerHousehold`), découpage 80/20, standardisation ajustée sur l'entraînement seulement |
| `etape3_entrainement_modeles.py` | Régression linéaire et forêt aléatoire (100 arbres) |
| `etape4_evaluation_comparaison.py` | RMSE sur l'ensemble de test, importance des variables, sauvegarde et rechargement du modèle |
| `pipeline.py` | Enchaîne les quatre étapes |

Le carnet `notebooks/regression-immobilier.ipynb` exécute les mêmes étapes pas à pas.

## Résultats

| Modèle | RMSE sur le test (centaines de milliers de dollars) |
|---|---|
| Régression linéaire | 0,674 |
| Forêt aléatoire | **0,506** |

La forêt aléatoire réduit l'erreur d'environ un quart : elle capte les relations non linéaires que le modèle linéaire ignore. Le revenu médian (`MedInc`) porte à lui seul 52 % de l'importance, devant l'occupation moyenne (13 %) et la position géographique.

![Distribution de la cible](figures/distribution_cible.png)
![Importance des variables](figures/importance_variables.png)

La distribution de la cible est asymétrique et plafonnée à 5,0 : les prix supérieurs ont été tronqués dans le jeu d'origine.

## Pistes

- Réglage des hyperparamètres de la forêt par recherche en grille et validation croisée.
- Gradient boosting (XGBoost, LightGBM).
- Traitement des valeurs plafonnées et des valeurs aberrantes.
