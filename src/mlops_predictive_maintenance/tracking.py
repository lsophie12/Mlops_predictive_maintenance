"""Suivi des entraînements avec MLflow."""

import os
from pathlib import Path

from .artifacts import dataset_sha256

SKOPS_TRUSTED_TYPES = [
    "mlops_predictive_maintenance.feature_engineering.create_features",
    "mlops_predictive_maintenance.preprocessing.validate_raw_schema",
    "sklearn.tree._tree.Tree",
]


def _flatten_metrics(metrics: dict, prefix: str) -> dict[str, float]:
    """Aplati les métriques de validation et de test pour MLflow."""
    return {
        f"{prefix}_{name}": float(value)
        for name, value in metrics.items()
        if isinstance(value, int | float)
    }


def log_training_run(
    model,
    result: dict,
    data_path: str | Path,
    *,
    folds: int,
    experiment_name: str = "predictive-maintenance",
    tracking_uri: str | None = None,
) -> str:
    """Enregistre le résultat d'un entraînement dans MLflow."""
    import mlflow  # noqa: I001
    import mlflow.sklearn

    default_uri = f"sqlite:///{Path('mlflow.db').resolve()}"
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", default_uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"{result['model']}-training") as run:
        mlflow.log_params(
            {
                "model": result["model"],
                "threshold": result["threshold"],
                "folds": folds,
                "data_path": str(data_path),
                "model_version": os.getenv("MODEL_VERSION", "v1"),
                "dataset_version": os.getenv("DATASET_VERSION", "v1"),
                "dataset_sha256": dataset_sha256(data_path),
            }
        )
        mlflow.log_metrics(
            {
                **_flatten_metrics(result["validation_metrics"], "validation"),
                **_flatten_metrics(result["test_metrics"], "test"),
            }
        )
        mlflow.sklearn.log_model(
            model,
            name="champion_model",
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
    return run.info.run_id
