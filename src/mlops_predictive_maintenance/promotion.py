"""Porte de promotion des modèles enregistrés dans MLflow."""

import argparse
import os

MODEL_NAME = "predictive-maintenance"
PROMOTION_METRICS = (
    "test_f2",
    "test_average_precision",
    "test_recall",
)


def promote_challenger_if_better(
    *,
    tracking_uri: str | None = None,
    model_name: str = MODEL_NAME,
) -> bool:
    """Promouvra le challenger si ses métriques de test ne régressent pas."""
    from mlflow.exceptions import MlflowException

    import mlflow

    mlflow.set_tracking_uri(
        tracking_uri
        or os.getenv("MLFLOW_TRACKING_URI")
        or "sqlite:///mlflow.db"
    )
    client = mlflow.MlflowClient()
    challenger = client.get_model_version_by_alias(model_name, "challenger")

    try:
        champion = client.get_model_version_by_alias(model_name, "champion")
    except MlflowException:
        client.set_registered_model_alias(
            name=model_name,
            alias="champion",
            version=challenger.version,
        )
        print(f"Aucun champion existant : version {challenger.version} promue.")
        return True

    challenger_metrics = client.get_run(challenger.run_id).data.metrics
    champion_metrics = client.get_run(champion.run_id).data.metrics
    comparison = {
        metric: (
            challenger_metrics.get(metric),
            champion_metrics.get(metric),
        )
        for metric in PROMOTION_METRICS
    }
    missing_metrics = [
        metric
        for metric, (challenger_value, champion_value) in comparison.items()
        if challenger_value is None or champion_value is None
    ]
    if missing_metrics:
        raise ValueError(f"Métriques absentes pour la promotion : {missing_metrics}")

    is_better_or_equal = all(
        challenger_value >= champion_value
        for challenger_value, champion_value in comparison.values()
    )
    if not is_better_or_equal:
        print("Promotion refusée : une métrique du challenger est inférieure.")
        print(comparison)
        return False

    client.set_registered_model_alias(
        name=model_name,
        alias="champion",
        version=challenger.version,
    )
    print(f"Promotion acceptée : version {challenger.version} devient champion.")
    print(comparison)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluer la porte de promotion MLflow")
    parser.add_argument("--tracking-uri")
    parser.add_argument("--model-name", default=MODEL_NAME)
    args = parser.parse_args()
    promoted = promote_challenger_if_better(
        tracking_uri=args.tracking_uri,
        model_name=args.model_name,
    )
    if not promoted:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
