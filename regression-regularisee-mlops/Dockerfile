# Image de l'API de prédiction. Les fichiers modeles/*.pkl sont produits par
# scripts/pipeline.py avant la construction de l'image.
FROM python:3.13-slim

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY scripts/app.py .
COPY modeles/lasso_model.pkl modeles/scaler.pkl modeles/

ENV DOSSIER_MODELES=/app/modeles
RUN useradd --create-home api
USER api

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
