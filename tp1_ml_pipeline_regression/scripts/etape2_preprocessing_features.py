import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_california_housing

def prepare_data():
    print("\n--- Phase II : Feature Engineering and Selection ---")
    
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    df.rename(columns={'MedHouseVal': 'Target'}, inplace=True)
    
    X = df.drop('Target', axis=1)
    y = df['Target']

    # Tâche 2.1 : Feature Engineering (Ratios)
    X['RoomsPerHousehold'] = X['AveRooms'] / X['AveOccup']
    X['BedroomsPerRoom'] = X['AveBedrms'] / X['AveRooms']
    X['PopulationPerHousehold'] = X['Population'] / X['AveOccup']
    
    print("\nNouvelles caractéristiques créées: RoomsPerHousehold, BedroomsPerRoom, PopulationPerHousehold")

    # Séparation des données
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Tâche 2.2 : Feature Scaling (StandardScaler)
    scaler = StandardScaler()
    
    # fit_transform uniquement sur train, transform sur test
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    print("\nPourquoi fit_transform sur train et transform sur test ?")
    print("Il est crucial de calculer la moyenne et l'écart-type uniquement sur l'ensemble d'entraînement pour éviter la 'fuite de données' (data leakage). Le modèle ne doit avoir aucune information sur la distribution de l'ensemble de test pendant l'entraînement.")

    print("\nÉchelle des données après standardisation (premières lignes):")
    print(X_train_scaled.head())

    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    prepare_data()
