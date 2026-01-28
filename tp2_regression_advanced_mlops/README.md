# TP 2: Practical Work: Regression ML Pipeline (Advanced)

## 1. Phase I: Advanced Linear Regression and Trade-off Analysis

### Relation entre Biais et Variance (Task 1.3)

Le compromis Biais-Variance est un concept central en Machine Learning :

- **Biais** : Erreur due à des hypothèses simplistes du modèle (Sous-apprentissage / Underfitting).
- **Variance** : Sensibilité du modèle aux petites fluctuations du jeu d'entraînement (Sur-apprentissage / Overfitting).
- **Régularisation** : En ajoutant un terme de pénalité à la fonction de coût, on augmente légèrement le biais pour réduire drastiquement la variance, ce qui améliore la capacité de généralisation sur des données non vues.

### Ridge vs LASSO (Task 1.4 & 1.5)

- **Ridge (L2)** : Ajoute la somme des carrés des coefficients. Elle réduit la magnitude des coefficients (tendant vers zéro sans jamais les atteindre exactement). Elle est utile pour gérer la multicollinéarité.
- **LASSO (L1)** : Ajoute la somme des valeurs absolues des coefficients. Elle introduit de la **Sparsité** (certains coefficients deviennent exactement nuls), effectuant ainsi une sélection automatique de caractéristiques.

## 2. Phase II: MLOps: From Modeling to Production

### Importance de sauvegarder le Scaleur (Task 2.1)

Il est impératif de sauvegarder l'objet `StandardScaler` car les nouvelles données en production doivent subir **exactement la même transformation** (même moyenne et même écart-type) que les données d'entraînement. Utiliser un nouveau scaleur sur les données de production fausserait les prédictions.

### Synthèse MLOps (Task 3.1)

L'utilisation de **Git, MLflow et Docker** est fondamentale pour :

- **Git** : Versionner le code et assurer la reproductibilité des expérimentations.
- **MLflow** : Suivre les hyperparamètres, les métriques et les artefacts des modèles au fil du temps.
- **Docker** : Garantir que l'environnement d'exécution est identique entre le développement et la production, évitant le problème du "ça marche sur ma machine".

### Monitoring Post-Production (Task 3.2)

Au-delà du RMSE, il faut surveiller :

1. **Data Drift** : Changement dans la distribution des données d'entrée par rapport aux données d'entraînement.
2. **Model Decay** : Dégradation de la performance du modèle au fil du temps à cause de l'évolution des comportements réels (Concept Drift).
