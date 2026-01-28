import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os

def prepare_customer_data():
    print("--- Phase I: Representative-Based Clustering (K-Means) ---")
    
    # Task 1.1: Data Preparation (Simulation)
    # columns: Annual_Income (k$), Spending_Score (1-100)
    X_sim = np.array([
        [15, 39], [17, 35], [18, 92], [20, 95], [23, 75], [78, 7], [75, 12],
        [77, 20], [79, 3], [40, 40], [42, 52], [45, 35], [55, 60], [58, 58],
        [80, 80], [82, 85], [85, 90], [25, 25], [30, 30] # Added more points for better clusters
    ])
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sim)
    
    print("Données standardisées (5 premières lignes):")
    print(X_scaled[:5])
    
    os.makedirs('../plots', exist_ok=True)
    
    return X_sim, X_scaled, scaler

if __name__ == "__main__":
    prepare_customer_data()
