# MLOps — Maintenance prédictive

Projet de certification MLOps autour de la maintenance prédictive de machines industrielles. Le projet couvre le cycle de vie complet d’un modèle : préparation des données, entraînement, suivi des expériences, registre de modèles, déploiement d’une API, interface utilisateur, monitoring de dérive et réentraînement.

> **Auteur :** Sophie
> **Python :** 3.12
> **Modèle :** classification binaire du risque de défaillance

## 1. Contexte et objectifs

Une machine industrielle peut tomber en panne en fonction de sa température, de sa vitesse de rotation, de son couple et de l’usure de son outil. L’objectif est de prédire le risque de défaillance à partir de ces caractéristiques.

Le projet ne se limite pas à produire un modèle. Il industrialise l’ensemble du cycle MLOps :

- entraîner et comparer plusieurs modèles scikit-learn/XGBoost ;
- suivre les paramètres, métriques et artefacts avec MLflow ;
- enregistrer les versions dans le Model Registry ;
- distinguer le modèle `challenger` du modèle `champion` ;
- exposer le modèle via une API REST FastAPI ;
- fournir une interface de prédiction Streamlit ;
- journaliser les prédictions dans Google Cloud Logging ;
- détecter la dérive avec Evidently ;
- déclencher automatiquement un réentraînement challenger en cas de dérive ;
- tester et construire les composants avec GitHub Actions.

La promotion du challenger en champion et le rollback restent des opérations contrôlées manuellement. Une dérive détectée ne redéploie donc pas directement l’API.

## 2. Architecture

<img width="1534" height="1080" alt="Capture d&#39;écran 2026-12-10 095433" src="https://github.com/user-attachments/assets/2109954a-6bb2-46ad-b606-b4f9023c7f88" />

Le flux principal est le suivant :

```text
GitHub Actions
      ↓
Dataset CSV dans AWS S3 → entraînement et évaluation
      ↓
MLflow Tracking Server sur Cloud Run
      ├── NeonDB : runs, paramètres, métriques et Model Registry
      └── AWS S3 : artefacts MLflow et modèles
      ↓
API FastAPI + Streamlit sur Cloud Run
      ↓
Logs JSON de prédiction dans Google Cloud Logging
      ↓
Evidently dans GitHub Actions
      ├── rapport HTML/JSON et artefact GitHub
      └── réentraînement automatique du challenger si dérive
```

Le monitoring construit un jeu de référence à partir d’un échantillon du CSV complet stocké dans S3. Il le compare aux features brutes et dérivées extraites des logs de prédiction de l’API. Aucun fichier de prédictions séparé n’est nécessaire.

## 3. Pile technique

| Domaine | Technologie | Rôle |
|---|---|---|
| Langage | Python 3.12 | Code applicatif et scripts |
| Environnement | uv | Installation, verrouillage et exécution des dépendances |
| Modèles | scikit-learn, XGBoost | Entraînement et comparaison des classifieurs |
| Tracking | MLflow 3.18 | Runs, métriques, artefacts et Model Registry |
| Backend MLflow | NeonDB PostgreSQL | Stockage des métadonnées MLflow |
| Artefacts | AWS S3 | Dataset, modèles et artefacts MLflow |
| API | FastAPI + Uvicorn | Endpoint `/predict` et documentation Swagger |
| Interface | Streamlit | Formulaire de prédiction |
| Conteneurs | Docker | Packaging des services |
| Déploiement | Google Cloud Run | MLflow, API et Streamlit |
| Logs | Google Cloud Logging | Logs JSON des prédictions API |
| Monitoring ML | Evidently | Détection de dérive des features |
| CI/CD | GitHub Actions | Tests, entraînement, monitoring et réentraînement |

Google Cloud Monitoring n’est pas requis par la consigne principale. Cloud Logging est utilisé pour les prédictions et Evidently pour la dérive du modèle.

## 4. Structure du dépôt

```text
test_mlops/
├── .github/workflows/
│   ├── ci.yml                 # qualité, tests unitaires et builds Docker
│   ├── train.yml              # entraînement candidat et porte de promotion
│   ├── monitoring.yml         # logs API, rapport Evidently et dérive
│   └── retrain.yml            # réentraînement du challenger
├── api/
│   ├── app.py                 # API FastAPI et endpoint /predict
│   └── Dockerfile             # image API
├── streamlit/
│   ├── app.py                 # interface utilisateur
│   └── Dockerfile             # image Streamlit
├── mlflow/
│   └── Dockerfile             # Dockerfile MLflow alternatif
├── Dockerfile.mlflow          # Dockerfile MLflow utilisé avec contexte racine
├── monitoring/
│   └── run_monitoring.py      # chargement logs, Evidently et rapports
├── src/mlops_predictive_maintenance/
│   ├── artifacts.py           # sauvegarde et chargement des modèles
│   ├── evaluation.py          # métriques et évaluation
│   ├── feature_engineering.py # features dérivées
│   ├── model_comparison.py    # comparaison des modèles
│   ├── preprocessing.py       # préparation des données
│   ├── promotion.py           # porte champion/challenger
│   ├── tracking.py            # journalisation MLflow
│   └── training.py            # pipeline d’entraînement
├── tests/
│   ├── unit/                  # tests sans services externes
│   ├── integration/           # tests intégration API/modèles
│   └── fixtures/monitoring/   # jeux de logs de test
├── data/                      # données locales non destinées aux secrets
├── notebooks/eda.ipynb        # exploration et vérification des données
├── docs/                      # architecture et documentation
├── pyproject.toml             # dépendances et configuration uv
└── uv.lock                   # versions verrouillées
```

## 5. Prérequis

### Outils locaux

- Python 3.12 ;
- [uv](https://docs.astral.sh/uv/) ;
- Docker, pour construire les images localement ;
- Git et un dépôt GitHub ;
- Google Cloud CLI (`gcloud`), pour lire les logs si le monitoring est exécuté localement ;
- AWS CLI, si le dataset doit être téléchargé depuis S3 localement.

### Services cloud

- un bucket AWS S3 contenant le CSV de maintenance ;
- un compte IAM AWS autorisé à lire le dataset et à écrire les artefacts MLflow ;
- une base PostgreSQL Neon pour le backend MLflow ;
- un projet Google Cloud avec Cloud Run, Cloud Logging, Artifact Registry et Cloud Build activés ;
- un compte de service GCP utilisé par GitHub Actions pour lire les logs ;
- trois services Cloud Run : MLflow, API et Streamlit.

## 6. Configuration et secrets

Ne jamais versionner `.env`, une clé AWS ou une clé de compte de service GCP. Le fichier `.env.example` indique uniquement les noms de variables.

### Configuration locale

Créer un fichier `.env` local à partir de `.env.example`, puis renseigner les valeurs dans l’environnement local. Ne pas copier ces valeurs dans le README ni dans GitHub.

Les variables sont regroupées dans [.env.example](./.env.example) par environnement. Les valeurs ci-dessous sont des exemples de noms et de rôles, jamais des secrets réels.

#### Variables communes et locales

| Variable | Usage |
|---|---|
| `MLFLOW_BACKEND_STORE_URI` | URI PostgreSQL Neon utilisée par MLflow |
| `MLFLOW_TRACKING_URI` | URL publique du serveur MLflow |
| `MODEL_URI` | Modèle chargé par l’API, par exemple `models:/predictive-maintenance@champion` |
| `MLFLOW_ARTIFACTS_DESTINATION` | Préfixe S3 des artefacts MLflow |
| `DATASET_S3_URI` | URI complète du CSV S3 |
| `AWS_ACCESS_KEY_ID` | Identifiant de clé AWS |
| `AWS_SECRET_ACCESS_KEY` | Clé secrète AWS |
| `AWS_DEFAULT_REGION` | Région du bucket S3, par exemple `eu-west-3` |
| `GCP_PROJECT_ID` | Projet Google Cloud utilisé par le monitoring |
| `API_CLOUD_RUN_SERVICE` | Nom du service Cloud Run de l’API |
| `API_URL` | URL de l’API appelée par Streamlit |
| `DEFAULT_PORT` | Port local de l’API FastAPI, `8000` par défaut |
| `MODEL_PATH` | Chemin d’un modèle local, uniquement si l’API n’utilise pas MLflow |
| `METADATA_PATH` | Chemin des métadonnées du modèle local |

#### MLflow sur Cloud Run

Le service MLflow utilise `MLFLOW_BACKEND_STORE_URI` pour NeonDB et `MLFLOW_ARTIFACTS_DESTINATION` pour le préfixe S3 des artefacts. Il utilise également les trois variables AWS. `PORT` est fourni automatiquement par Cloud Run.

#### API et Streamlit sur Cloud Run

L’API utilise `MLFLOW_TRACKING_URI`, `MODEL_URI` et les variables AWS pour charger le champion depuis MLflow/S3. Streamlit utilise uniquement `API_URL` pour appeler l’API. Les valeurs propres aux services Cloud Run sont à renseigner dans leurs secrets respectifs, pas dans GitHub.

### GitHub Actions

Dans **Settings → Secrets and variables → Actions**, créer au minimum les secrets utilisés par les workflows :

- `AWS_ACCESS_KEY_ID` ;
- `AWS_SECRET_ACCESS_KEY` ;
- `AWS_DEFAULT_REGION` ;
- `DATASET_S3_URI` ;
- `MLFLOW_TRACKING_URI` ;
- `GCP_SA_KEY` : contenu JSON complet du compte de service GCP ;
- `GCP_PROJECT_ID` ;
- `API_CLOUD_RUN_SERVICE`.

`GCP_SA_KEY` est le JSON complet du compte de service GCP. Le compte doit pouvoir lire les journaux Cloud Run (`roles/logging.viewer`). Les noms `GCP_REGION`, `GCP_ARTIFACT_REPOSITORY`, `API_SERVICE_NAME` et `PREDICTIONS_S3_URI` ne sont pas utilisés par le pipeline actuel et ne doivent pas être créés.

Les secrets SMTP (`SMTP_SERVER`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `ML_NOTIFICATION_TO`, `ML_NOTIFICATION_FROM`) sont nécessaires uniquement si les notifications de réentraînement par e-mail sont activées.

## 7. Installation locale

```bash
uv python install 3.12
uv sync --group dev --group eda --group training --group api --group streamlit --group monitoring
```

Vérifier la qualité et les tests :

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest tests/unit
```

## 8. Entraînement et promotion

Le workflow **Entraînement classique et promotion** est déclenché par un push pertinent sur `main` ou manuellement depuis GitHub Actions.

Il effectue les étapes suivantes :

1. télécharge le CSV depuis S3 ;
2. installe les dépendances avec uv ;
3. entraîne un ou plusieurs modèles ;
4. enregistre le résultat dans MLflow avec l’alias `challenger` ;
5. compare le challenger au champion sur `test_f2`, `test_average_precision` et `test_recall` ;
6. déplace l’alias `champion` si la porte est franchie ;
7. publie les artefacts du workflow.

Exemple local :

```bash
uv run python -m mlops_predictive_maintenance.training \
  --data-path data/predictive_maintenance.csv \
  --model random_forest \
  --features "type,air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm,tool_wear_min,temp_diff,power_w,tool_wear_torque" \
  --parameters '{}' \
  --output-dir models/candidate \
  --register-alias challenger

uv run python -m mlops_predictive_maintenance.promotion
```

### Métriques utilisées

Les métriques sont calculées sur le jeu de test après que le seuil de décision a été choisi sur le jeu de validation :

| Métrique | Rôle |
|---|---|
| `average_precision` | Mesure la qualité du classement des probabilités, particulièrement utile lorsque les pannes sont minoritaires. |
| `roc_auc` | Mesure la capacité générale du modèle à distinguer les machines en panne des machines normales. |
| `precision` | Parmi les alertes émises, proportion de vraies pannes. Elle limite les fausses alertes. |
| `recall` | Parmi les vraies pannes, proportion détectée. Elle limite les pannes manquées. |
| `f2` | F-mesure qui donne deux fois plus de poids au recall qu’à la précision, car manquer une panne est plus critique qu’une fausse alerte. |
| `threshold` | Seuil de probabilité à partir duquel la prédiction devient positive. Il est optimisé sur la validation avec F2. |

### Porte de promotion

L’entraînement ne remplace pas automatiquement le modèle utilisé en production. Le workflow :

1. entraîne le modèle demandé ;
2. l’enregistre dans MLflow avec l’alias `challenger` ;
3. récupère les métriques du challenger et du `champion` ;
4. compare `test_f2`, `test_average_precision` et `test_recall` ;
5. accepte la promotion seulement si le challenger est au moins aussi bon sur chacune de ces métriques ;
6. déplace alors l’alias `champion` vers la nouvelle version.

Le choix d’une comparaison conjointe évite de promouvoir un modèle qui améliorerait une métrique tout en dégradant fortement la détection des pannes.

### Challenger et champion

- **Challenger** : dernier modèle entraîné. Il est enregistré et évaluable, mais il n’est pas encore servi par l’API.
- **Champion** : modèle validé et utilisé par l’API via `models:/predictive-maintenance@champion`.

Le réentraînement automatique produit uniquement un nouveau `challenger`. Il ne change pas l’alias `champion` et ne redéploie pas l’API. Cette séparation protège la production contre une promotion non vérifiée.

## 9. Où sont stockées les données ?

| Élément | Emplacement | Contenu |
|---|---|---|
| Dataset | AWS S3, URI `DATASET_S3_URI` | CSV utilisé pour l’entraînement et l’échantillon de référence du monitoring |
| Runs MLflow | NeonDB PostgreSQL | expériences, paramètres, métriques, tags et informations de versions |
| Model Registry | NeonDB via MLflow | modèle `predictive-maintenance`, versions et alias `challenger`/`champion` |
| Artefacts MLflow | AWS S3, préfixe `MLFLOW_ARTIFACTS_DESTINATION` | modèles sérialisés, fichiers d’environnement, métadonnées et artefacts de runs |
| Prédictions API | Google Cloud Logging | événements JSON avec features, probabilité, prédiction et version du modèle |
| Rapports Evidently | GitHub Actions Artifacts | rapports HTML/JSON, `drift_summary.json` et `monitoring_summary.json` |
| Secrets | GitHub Secrets, Cloud Run Secret Manager ou `.env` local | clés et URI sensibles, jamais dans Git |

## 10. Déploiement sur Cloud Run

Les trois services peuvent rester dans le même dépôt. Chaque service possède son propre Dockerfile et son propre service Cloud Run.

### MLflow

Avec Cloud Run **Connect Repo**, utiliser le contexte racine `/` et le fichier `Dockerfile.mlflow`. Configurer les secrets runtime :

- `MLFLOW_BACKEND_STORE_URI` ;
- `MLFLOW_ARTIFACTS_DESTINATION` ;
- `AWS_ACCESS_KEY_ID` ;
- `AWS_SECRET_ACCESS_KEY` ;
- `AWS_DEFAULT_REGION`.

MLflow écoute sur le port `8080`. Après le premier déploiement réussi, l’URL Cloud Run devient la valeur de `MLFLOW_TRACKING_URI`.

### API

Utiliser le contexte racine `/` et le fichier `api/Dockerfile`. L’API expose :

- `GET /` : message d’accueil ;
- `GET /health` : état de l’API et modèle chargé ;
- `POST /predict` : prédiction du risque de défaillance ;
- `GET /docs` : documentation Swagger.

L’API utilise `MODEL_URI`, généralement `models:/predictive-maintenance@champion`, et écoute sur le port `8000`.

Exemple :

```bash
curl -X POST "https://<url-api>/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "type": "M",
    "air_temperature_k": 300,
    "process_temperature_k": 310,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40,
    "tool_wear_min": 100
  }'
```

Chaque prédiction est écrite en JSON dans la sortie standard du conteneur. Cloud Run l’enregistre alors dans Cloud Logging.

### Streamlit

Utiliser le contexte racine `/` et le fichier `streamlit/Dockerfile`. Renseigner `API_URL` avec l’URL publique de l’API. Streamlit écoute sur le port `8501`.

## 11. Monitoring et réentraînement

Le workflow **Monitoring et réentraînement** est exécuté quotidiennement à 02:00 UTC ou manuellement.

1. télécharge le CSV complet depuis S3 ;
2. extrait les prédictions récentes de Cloud Logging, sur une fenêtre de 7 jours ;
3. construit un échantillon de référence à partir du CSV ;
4. applique le même feature engineering aux deux jeux ;
5. compare les features brutes et dérivées avec Evidently ;
6. génère `data_drift_report.html`, `data_drift_report.json`, `monitoring_summary.json` et `drift_summary.json` ;
7. archive les rapports comme artefacts GitHub ;
8. déclenche `retrain.yml` si une dérive est détectée.

En l’absence de labels réels en production, le monitoring mesure la dérive des entrées et des prédictions. Il ne prétend pas mesurer l’accuracy réelle en ligne.

Tester localement avec des logs JSON :

```bash
uv run python -m monitoring.run_monitoring \
  --reference-path data/predictive_maintenance.csv \
  --current-path data/api_logs.json \
  --sample-size 5000
```

Les fixtures de test peuvent être envoyées à l’API avec :

```bash
uv run python tests/fixtures/monitoring/send_batch_to_api.py \
  tests/fixtures/monitoring/predictions_no_drift.jsonl \
  --api-url "https://<url-api>" \
  --timeout 60
```

## 12. Workflows GitHub Actions

| Workflow | Déclenchement | Fonction |
|---|---|---|
| `CI` | push / pull request | Ruff, tests unitaires et builds Docker API/Streamlit |
| `Entraînement classique et promotion` | push ciblé sur `main` / manuel | entraînement, challenger et porte de promotion |
| `Monitoring et réentraînement` | quotidien / manuel | logs Cloud Run, Evidently, rapports et déclenchement du retrain |
| `Réentraînement challenger` | appelé par monitoring / manuel | entraîne un challenger sans le promouvoir |

Le workflow `Dependabot Updates` est géré automatiquement par GitHub et ne correspond pas au pipeline métier du projet.

## 13. Versioning et rollback

MLflow conserve les versions du modèle dans le Model Registry :

- `challenger` : dernier modèle entraîné, non encore validé ;
- `champion` : modèle servi par l’API.

Pour effectuer un rollback, déplacer manuellement l’alias `champion` vers une version MLflow précédente. L’API doit ensuite être redémarrée ou redéployée afin de recharger l’alias.

## 14. Tests et validation

```bash
uv run pytest tests/unit
uv run pytest tests/integration
```

Les tests unitaires couvrent notamment les artefacts, l’évaluation, le feature engineering, le monitoring, la promotion, le tracking et l’entraînement. Les tests d’intégration vérifient l’API, l’évaluation et la comparaison de modèles.

Avant un push :

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest tests/unit
git status --short
```

Vérifier qu’aucun secret ou fichier `.env` n’est suivi par Git.

## 15. Limites et améliorations possibles

- la promotion du champion lors d'un réentrainement et le rollback restent manuels ;
- l’API est redéployée manuellement après une promotion ;
- le monitoring utilise les logs Cloud Run sur une fenêtre glissante de 7 jours ;
