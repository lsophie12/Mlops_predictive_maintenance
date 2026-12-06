import json

import pandas as pd
from fastapi.testclient import TestClient

from api.app import create_app


class DummyModel:
    def predict_proba(self, features: pd.DataFrame):
        assert list(features.columns) == [
            "type",
            "air_temperature_k",
            "process_temperature_k",
            "rotational_speed_rpm",
            "torque_nm",
            "tool_wear_min",
        ]
        return [[0.2, 0.8]]


def test_predict_returns_probability_and_prediction(tmp_path, monkeypatch, capsys):
    model_path = tmp_path / "model.pkl"
    metadata_path = tmp_path / "metadata.json"
    import pickle

    model_path.write_bytes(pickle.dumps(DummyModel()))
    metadata_path.write_text(
        json.dumps({"model": "random_forest", "threshold": 0.5}),
        encoding="utf-8",
    )
    monkeypatch.setattr("api.app.load_model", lambda path: DummyModel())

    client = TestClient(create_app(model_path, metadata_path))
    response = client.post(
        "/predict",
        json={
            "machine_id": "M14860",
            "type": "M",
            "air_temperature_k": 300,
            "process_temperature_k": 310,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40,
            "tool_wear_min": 100,
        },
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == 1
    assert response.json()["failure_probability"] == 0.8
    assert response.json()["model_version"] == "unknown"
    log_record = json.loads(capsys.readouterr().out)
    assert log_record["prediction"] == 1
    assert log_record["failure_probability"] == 0.8
