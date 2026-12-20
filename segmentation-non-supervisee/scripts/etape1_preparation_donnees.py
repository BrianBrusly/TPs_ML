import numpy as np
from sklearn.preprocessing import StandardScaler

def prepare_customer_data():
    print("--- Phase I : segmentation par représentants (K-Means) ---")
    
    # Tâche 1.1 : données clients simulées
    # colonnes : revenu annuel (k$), score de dépenses (1 à 100)
    X_sim = np.array([
        [15, 39], [17, 35], [18, 92], [20, 95], [23, 75], [78, 7], [75, 12],
        [77, 20], [79, 3], [40, 40], [42, 52], [45, 35], [55, 60], [58, 58],
        [80, 80], [82, 85], [85, 90], [25, 25], [30, 30]
    ])
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sim)
    
    print("Données standardisées (5 premières lignes) :")
    print(X_scaled[:5])
    
    return X_sim, X_scaled, scaler

if __name__ == "__main__":
    prepare_customer_data()
