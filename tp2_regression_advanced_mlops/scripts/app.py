from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel

app = FastAPI()

# Load model and scaler
model = joblib.load('models/lasso_model.pkl')
scaler = joblib.load('models/scaler.pkl')

class DiabetesData(BaseModel):
    features: list

@app.get("/")
def read_root():
    return {"message": "Diabetes Prediction API is running"}

@app.post("/predict")
def predict(data: DiabetesData):
    feat_array = np.array(data.features).reshape(1, -1)
    scaled_feat = scaler.transform(feat_array)
    prediction = model.predict(scaled_feat)[0]
    return {"prediction": float(prediction)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
