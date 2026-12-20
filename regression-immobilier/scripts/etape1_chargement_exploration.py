import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from pathlib import Path

FIGURES = Path(__file__).resolve().parent.parent / "figures"

def load_and_explore():
    print("--- Phase I : chargement, nettoyage et visualisation des données ---")
    FIGURES.mkdir(exist_ok=True)
    
    # Tâche 1.1 : Chargez le jeu de données California Housing
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    df.rename(columns={'MedHouseVal': 'Target'}, inplace=True)

    print("Description du DataFrame:")
    print(df.info())
    
    print("\nPremières lignes:")
    print(df.head())

    # Tâche 1.2 : Statistiques descriptives et gestion des valeurs manquantes
    print("\nStatistiques descriptives (describe()):")
    print(df.describe())
    
    missing_values = df.isnull().sum()
    print("\nValeurs manquantes par colonne:")
    print(missing_values)
    
    if missing_values.sum() == 0:
        print("\nAucune valeur manquante détectée.")
    else:
        print("\nPlan pour gérer les valeurs manquantes: Utiliser SimpleImputer (moyenne ou médiane) si nécessaire.")

    # Tâche 1.3 : Séparer les caractéristiques (X) de la variable cible (y)
    X = df.drop('Target', axis=1)
    y = df['Target']
    
    # Tâche 1.4 : Visualiser la distribution de la variable cible
    plt.figure(figsize=(8, 6))
    sns.histplot(df['Target'], bins=50, kde=True)
    plt.title('Distribution de la valeur médiane des maisons (Target)')
    plt.xlabel('Prix médian (centaines de milliers de dollars)')
    plt.savefig(FIGURES / "distribution_cible.png")
    if matplotlib.get_backend().lower() != "agg":  # carnet ou fenêtre
        plt.show()
    plt.close()
    print("\nCommentaire sur la distribution: La distribution est asymétrique à droite (positive skew) avec une concentration de valeurs à la borne supérieure (5.0), indiquant probablement un plafonnement des prix dans le dataset.")

    # Tâche 1.5 : Matrice de corrélation
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Matrice de Corrélation')
    plt.savefig(FIGURES / "matrice_correlation.png")
    if matplotlib.get_backend().lower() != "agg":  # carnet ou fenêtre
        plt.show()
    plt.close()
    
    medinc_corr = df.corr()['Target']['MedInc']
    print(f"\nImpact de MedInc (Revenu Médian) sur Target: Corrélation de {medinc_corr:.2f}. C'est la caractéristique la plus fortement corrélée positivement avec le prix des maisons.")

    return df, X, y

if __name__ == "__main__":
    load_and_explore()
