"""API de prédiction de la progression du diabète (modèle LASSO)."""

import os
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODELES = Path(os.environ.get("DOSSIER_MODELES", Path(__file__).resolve().parent.parent / "modeles"))

model = joblib.load(MODELES / "lasso_model.pkl")
scaler = joblib.load(MODELES / "scaler.pkl")

app = FastAPI(title="Prédiction de la progression du diabète")


class DiabetesData(BaseModel):
    # Les dix variables du jeu Diabetes de scikit-learn, dans leur ordre :
    # age, sex, bmi, bp, s1, s2, s3, s4, s5, s6.
    features: list[float] = Field(min_length=10, max_length=10)


@app.get("/")
def read_root():
    return {"message": "API de prédiction en service"}


@app.post("/predict")
def predict(data: DiabetesData):
    feat_array = np.array(data.features).reshape(1, -1)
    scaled_feat = scaler.transform(feat_array)
    prediction = model.predict(scaled_feat)[0]
    return {"prediction": float(prediction)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
