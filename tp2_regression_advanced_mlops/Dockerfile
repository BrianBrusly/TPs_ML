# 1. Utiliser une image de base Python légère
FROM python:3.9-slim

# 2. Définir le répertoire de travail
WORKDIR /app

# 3. Copier le fichier de dépendances et installer les packages
# On suppose que requirements.txt contient : fastapi, uvicorn, scikit-learn, numpy, joblib
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copier les modèles sauvegardés et le code de l'API
COPY scripts/app.py .
COPY models/lasso_model.pkl models/
COPY models/scaler.pkl models/

# 5. Commande pour démarrer l'application API
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
