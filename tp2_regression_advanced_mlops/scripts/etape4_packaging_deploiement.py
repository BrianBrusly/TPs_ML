import joblib
import os
import numpy as np

def package_model(model, scaler):
    print("\n--- Packaging and Deployment ---")
    
    # Task 2.1: Packaging
    os.makedirs('../models', exist_ok=True)
    joblib.dump(scaler, '../models/scaler.pkl')
    joblib.dump(model, '../models/lasso_model.pkl')
    print("Scaler and LASSO model saved in ../models/.")

def predict_new_data(raw_data, model_path='../models/lasso_model.pkl', scaler_path='../models/scaler.pkl'):
    """Simulates the prediction pipeline in production."""
    try:
        loaded_scaler = joblib.load(scaler_path)
        loaded_model = joblib.load(model_path)
        
        # Step 1: Raw data transformation
        # raw_data must be reshaped if it's a single sample
        if len(raw_data.shape) == 1:
            raw_data = raw_data.reshape(1, -1)
            
        scaled_data = loaded_scaler.transform(raw_data)
        
        # Step 2: Prediction
        prediction = loaded_model.predict(scaled_data)[0]
        return prediction
    except Exception as e:
        print(f"Error in prediction pipeline: {e}")
        return None

if __name__ == "__main__":
    pass
