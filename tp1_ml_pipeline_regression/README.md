# Travaux Pratiques 1: Regression & Pipeline ML

## Synthèse du Pipeline ML

Dans ce TP, nous avons mis en place un pipeline complet de Machine Learning pour prédire le prix médian des maisons en Californie.

### Étapes clés

1. **Exploration des données** : Chargement du dataset `California Housing` et analyse des corrélations. Nous avons identifié que le revenu médian (`MedInc`) est le principal levier du prix des maisons.
2. **Feature Engineering** : Création de ratios pertinents (`RoomsPerHousehold`, `BedroomsPerRoom`, `PopulationPerHousehold`) pour capturer la densité et l'occupation des logements au-delà des valeurs brutes.
3. **Prétraitement** : Standardisation des données avec `StandardScaler` pour assurer que toutes les variables contribuent équitablement aux modèles.
4. **Modélisation** : Confrontation d'un modèle linéaire (Régression Linéaire) et d'un modèle non-linéaire (Random Forest).
5. **Évaluation** : Utilisation du RMSE pour comparer les performances.

### Résultats principaux

- Le modèle **Random Forest** a surpassé la régression linéaire avec un RMSE significativement plus bas, prouvant sa capacité à mieux modéliser les relations complexes et non-linéaires du dataset.
- L'importance des caractéristiques confirme que `MedInc` et les nouveaux ratios créés jouent un rôle crucial dans la prédiction.

### Améliorations possibles (Bonus)

- Optimisation des hyperparamètres via `GridSearchCV` pour le Random Forest.
- Test de modèles de Gradient Boosting (XGBoost, LightGBM).
- Analyse et traitement plus fin des valeurs aberrantes (outliers) pour améliorer la robustesse.
