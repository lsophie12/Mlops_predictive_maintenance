# Image Python légère contenant Python 3.12.
FROM python:3.12-slim

# Copie uv et uvx depuis l'image officielle uv.
COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/

# Répertoire de travail à l'intérieur du conteneur.
WORKDIR /app

# Variables d'environnement
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

# Copier les fichiers de définition des dépendances dans le conteneur
# pyproject.toml décrit les dépendances et uv.lock fixe leurs versions
COPY pyproject.toml uv.lock ./

# Copier le code partagé et le code de l'API dans le contneur
COPY src ./src
COPY api ./api

# Synchroniser l'environnement et installer les groupes nécessaires à l'API.
# --frozen respecte exactement les versions de uv.lock.
# Le groupe training fournit scikit-learn et XGBoost pour le pipeline chargé.
# Le groupe api fournit aussi MLflow pour charger l'alias champion.
RUN uv sync \
    --frozen \
    --no-default-groups \
    --group api \
    --group training

# Port utilisé par l'API dans le conteneur
EXPOSE 8000

# Démarrer l'application FastAPI avec Uvicorn.
# 0.0.0.0 rend l'API accessible depuis l'extérieur du conteneur.
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
