import matplotlib

matplotlib.use("Agg")  # figures enregistrées dans figures/, sans fenêtre

from etape1_chargement_exploration import load_and_explore
from etape2_preprocessing_features import prepare_data
from etape3_entrainement_modeles import train_models
from etape4_evaluation_comparaison import evaluate_and_deploy

def main():
    print("==================================================")
    print("Régression : prix médian des logements (California Housing)")
    print("==================================================")
    
    # Phase I
    df, X, y = load_and_explore()
    
    # Phase II
    X_train_scaled, X_test_scaled, y_train, y_test = prepare_data()
    
    # Phase III
    lin_reg, forest_reg = train_models(X_train_scaled, y_train)
    
    # Phase IV
    evaluate_and_deploy(lin_reg, forest_reg, X_test_scaled, y_test, X_train_scaled.columns)
    
    print("\n--- Pipeline de régression terminé ---")

if __name__ == "__main__":
    main()
