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

# Copier le code de l'interface Streamlit dans le conteneur.
COPY streamlit ./streamlit

# Synchroniser l'environnement et installer uniquement les dépendances Streamlit.
# --frozen respecte exactement les versions de uv.lock.
# --no-install-project évite d'installer le projet lui-même.
RUN uv sync \
    --frozen \
    --no-install-project \
    --only-group streamlit

# Port utilisé par Streamlit dans le conteneur.
EXPOSE 8501

# Démarrer l'interface Streamlit.
# --server.address=0.0.0.0 rend l'interface accessible depuis l'extérieur
# du conteneur.
# --server.port indique le port d'écoute de Streamlit.
CMD ["streamlit", "run", "streamlit/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
