# Segmentation non supervisée

Regroupement sans étiquettes : segmentation de clients (revenu annuel, score de dépenses) avec K-Means, puis comparaison de K-Means, des mélanges gaussiens et de DBSCAN sur des données non globulaires (« deux lunes »). Les essais sont suivis dans MLflow.

## Étapes

| Script | Rôle |
|---|---|
| `etape1_preparation_donnees.py` | 19 clients simulés, standardisation |
| `etape2_kmeans_optimal.py` | Méthode du coude, indice de silhouette |
| `etape3_gmm_dbscan.py` | K-Means, GMM et DBSCAN sur 200 points en forme de lunes |
| `etape4_evaluation_visualisation.py` | Suivi MLflow de K-Means pour K = 3 et K = 4, sauvegarde des modèles |
| `pipeline.py` | Enchaîne les quatre étapes |

## Résultats

| K | Indice de silhouette | Inertie |
|---|---|---|
| 3 | 0,515 | 11,22 |
| 4 | **0,628** | 4,61 |

K = 4 donne des groupes plus compacts et mieux séparés. Sur les deux lunes, K-Means et GMM tranchent l'espace par une frontière presque droite et mêlent les deux formes ; DBSCAN, fondé sur la densité, retrouve les deux lunes et isole un point de bruit.

![Méthode du coude](figures/methode_du_coude.png)
![K-Means et GMM](figures/kmeans_et_gmm_lunes.png)
![DBSCAN](figures/dbscan_lunes.png)

## Notions

- **K-Means** s'appuie sur des centroïdes : efficace, mais limité aux formes globulaires et sensible à l'initialisation. **GMM** est probabiliste (algorithme EM) et accepte des groupes elliptiques. **DBSCAN** suit la densité, trouve des formes quelconques et détecte le bruit.
- **k plus proches voisins et regroupement.** Les k-NN classent un point d'après des voisins étiquetés ; le regroupement découvre une structure sans étiquette.
- **Mesures de similarité** autres qu'euclidienne : cosinus (texte, grande dimension), Jaccard (ensembles), Manhattan (L1).
- **Recherche de voisins.** Les arbres KD partitionnent l'espace (efficaces en faible dimension) ; le hachage sensible à la localité (LSH) donne une recherche approchée en grande dimension.
- **Appartenance mixte (LDA).** Contrairement à K-Means, où chaque point appartient à un seul groupe, LDA décrit un document comme un mélange de thèmes.
- **Surveillance en production.** Dérive des centroïdes, groupes qui se vident ou grossissent anormalement.
