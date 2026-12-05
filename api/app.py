import json
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from mlops_predictive_maintenance.artifacts import load_model

FEATURES = [
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
DEFAULT_PORT = int(os.getenv("DEFAULT_PORT", "8000"))


class PredictionRequest(BaseModel):
    """Caractéristiques brutes d'une machine."""

    machine_id: str | None = None
    type: str
    air_temperature_k: float
    process_temperature_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "type": "M",
                "air_temperature_k": 300.0,
                "process_temperature_k": 310.0,
                "rotational_speed_rpm": 1500.0,
                "torque_nm": 40.0,
                "tool_wear_min": 100.0,
            }
        }
    }


def create_app(
    model_path: str | Path = "models/champion/champion_model.pkl",
    metadata_path: str | Path = "models/champion/training_metadata.json",
    prediction_log_path: str | Path = "reports/predictions.jsonl",
    prediction_s3_uri: str | None = None,
    model_uri: str | None = None,
) -> FastAPI:
    """Crée l'application avec le modèle et le seuil indiqués."""
    if model_uri:
        from mlflow.tracking import MlflowClient

        import mlflow

        if not model_uri.startswith("models:/") or "@" not in model_uri:
            raise ValueError("model_uri doit être au format models:/nom@alias")
        model_name, model_alias = model_uri.removeprefix("models:/").split("@", 1)
        client = MlflowClient()
        model_version = client.get_model_version_by_alias(model_name, model_alias)
        run_data = client.get_run(model_version.run_id).data
        metadata = {
            "model": run_data.params.get("model", "unknown"),
            "threshold": run_data.params["threshold"],
            "model_version": run_data.params.get(
                "model_version", f"v{model_version.version}"
            ),
            "dataset_version": run_data.params.get("dataset_version", "unknown"),
            "dataset_sha256": run_data.params.get("dataset_sha256", "unknown"),
        }
        model = mlflow.sklearn.load_model(model_uri)
    else:
        model = load_model(model_path)
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    threshold = float(metadata["threshold"])
    s3_client = None
    s3_bucket = None
    s3_prefix = None
    if prediction_s3_uri:
        if not prediction_s3_uri.startswith("s3://"):
            raise ValueError("prediction_s3_uri doit commencer par s3://")
        from urllib.parse import urlparse

        parsed_uri = urlparse(prediction_s3_uri)
        s3_bucket = parsed_uri.netloc
        s3_prefix = parsed_uri.path.strip("/")
        if not s3_bucket:
            raise ValueError("prediction_s3_uri doit contenir un bucket S3")
        import boto3

        s3_client = boto3.client("s3")

    app = FastAPI(
        title="Predictive Maintenance API",
        description=(
            "Prédit le risque de défaillance d'une machine à partir de ses "
            "caractéristiques techniques."
        ),
        version="0.1.0",
    )

    @app.get("/")
    def root() -> dict[str, str]:
        """Retourne un message de bienvenue."""
        return {"message": "Bienvenue sur l'API de maintenance prédictive"}

    @app.get("/health")
    def health() -> dict[str, str]:
        """Vérifie que l'API fonctionne et indique le modèle chargé."""
        return {"status": "ok", "model": str(metadata["model"])}

    @app.post("/predict")
    def predict(request: PredictionRequest) -> dict[str, float | int | str]:
        """Retourne le risque de défaillance prédit pour une machine."""
        values = request.model_dump()
        features = pd.DataFrame([{name: values[name] for name in FEATURES}])
        probability = float(model.predict_proba(features)[0][1])
        prediction = int(probability >= threshold)
        timestamp = datetime.now(UTC)
        prediction_record = {
            "timestamp": timestamp.isoformat(),
            "machine_id": values["machine_id"],
            "model_version": metadata.get("model_version", "unknown"),
            "dataset_version": metadata.get("dataset_version", "unknown"),
            "dataset_sha256": metadata.get("dataset_sha256", "unknown"),
            **values,
            "failure_probability": probability,
            "prediction": prediction,
            "threshold": threshold,
            "model": metadata["model"],
        }
        log_path = Path(prediction_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(prediction_record) + "\n")

        if s3_client is not None:
            object_name = f"{timestamp:%Y/%m/%d}/{timestamp:%H%M%S}-{uuid4().hex}.json"
            object_key = f"{s3_prefix}/{object_name}" if s3_prefix else object_name
            s3_client.put_object(
                Bucket=s3_bucket,
                Key=object_key,
                Body=(json.dumps(prediction_record) + "\n").encode("utf-8"),
                ContentType="application/json",
            )
        return {
            "prediction": prediction,
            "failure_probability": probability,
            "threshold": threshold,
            "model_version": str(metadata.get("model_version", "unknown")),
        }

    return app


app = create_app(
    os.getenv("MODEL_PATH", "models/champion/champion_model.pkl"),
    os.getenv("METADATA_PATH", "models/champion/training_metadata.json"),
    os.getenv("PREDICTION_LOG_PATH", "reports/predictions.jsonl"),
    os.getenv("PREDICTIONS_S3_URI"),
    os.getenv("MODEL_URI"),
)


if __name__ == "__main__":
    uvicorn.run("api.app:app", host="0.0.0.0", port=DEFAULT_PORT)
