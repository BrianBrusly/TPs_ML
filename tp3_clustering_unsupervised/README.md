# TP 3: Clustering, Unsupervised Analysis, and MLOps

## 1. Phase I & II: Clustering Algorithms

### Comparaison des Algorithmes

- **K-Means** : Basé sur les représentants (centroïdes). Efficace mais limité aux formes globulaires et sensible aux initialisations.
- **GMM (Gaussian Mixture Models)** : Approche probabiliste utilisant l'algorithme EM. Plus flexible que K-Means car il gère des clusters elliptiques.
- **DBSCAN** : Basé sur la densité. Capable de trouver des formes complexes et de détecter naturellement le bruit (outliers).

## 2. Phase III: MLOps and Deployment

### Packaging et Rôle en Production (Task 3.2)

Le modèle de clustering (ex: K-Means) et le StandardScaleur sont packagés avec `joblib`.
**Rôle** : En production, ce package permet au département marketing de segmenter en temps réel les nouveaux clients pour leur proposer des offres ciblées.

### Monitoring Post-Production (Task 3.3)

1. **Centroid Drift** : Déplacement significatif des centroïdes, indiquant que les caractéristiques moyennes des segments clients évoluent.
2. **Cluster Size Distribution** : Si un cluster devient vide ou disproportionné, cela peut indiquer un changement radical dans le comportement client ou un problème de qualité de données.

## 3. Concepts Théoriques Avancés (Phase IV)

### k-NN Supervisé vs Clustering Non-Supervisé (Task 2.3)

- **k-NN** : Utilise des labels connus pour classer un nouveau point selon ses voisins.
- **Clustering** : Cherche à découvrir des structures cachées dans les données sans aucun label préalable.

### Métriques de Similarité (Task 2.3)

Au-delà de la distance Euclidienne :

1. **Similarité Cosinus** (Textuel/Haute dimension).
2. **Indice de Jaccard** (Ensembles de mots/ binaire).
3. **Distance de Manhattan** (L1).

### Optimisation de la Recherche (KD-Trees, LSH) (Task 2.4)

- **KD-Trees** : Partitionne l'espace de manière hiérarchique pour accélérer la recherche de voisins (efficace en basse dimension).
- **LSH (Locality-Sensitive Hashing)** : Mappe des points similaires vers les mêmes "buckets" avec une haute probabilité (efficace en haute dimension pour une recherche approximative).

### Mixed Membership Modeling (LDA) (Task 4.2)

Contrairement au K-Means où un point appartient à **un seul** cluster (Hard Clustering), la **LDA (Latent Dirichlet Allocation)** permet une appartenance mixte : un document est vu comme une distribution de plusieurs sujets (Topics), et chaque mot appartient à un sujet avec une certaine probabilité.
