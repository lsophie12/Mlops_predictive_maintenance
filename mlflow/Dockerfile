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

# Synchroniser l'environnement et installer les dépendances du groupe tracking
# --frozen respecte exactement les versions de uv.lock
# --no-install-project évite d'installer le projet lui-même
RUN uv sync \
    --frozen \
    --no-install-project \
    --only-group tracking

# Port utilisé par MLflow dans le conteneur.
EXPOSE 8080

# Démarre le serveur MLflow.
# sh -c permet de remplacer les variables d'environnement dans la commande.
# PORT est fourni par Cloud Run ; 8080 est utilisé par défaut en local.
# MLFLOW_BACKEND_STORE_URI pointe vers NeonDB.
# MLFLOW_ARTIFACTS_DESTINATION pointe vers le bucket S3.
# --serve-artifacts permet au serveur MLflow de gérer les échanges avec S3.
CMD ["sh", "-c", "mlflow server \
    --host 0.0.0.0 \
    --port ${PORT:-8080} \
    --backend-store-uri \"$MLFLOW_BACKEND_STORE_URI\" \
    --artifacts-destination \"$MLFLOW_ARTIFACTS_DESTINATION\" \
    --serve-artifacts \
    --allowed-hosts \"*\" \
    --cors-allowed-origins \"*\""]
