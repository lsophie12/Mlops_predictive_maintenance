import json

import pandas as pd
import pytest

import monitoring.run_monitoring as monitoring
from monitoring.run_monitoring import load_prediction_data, load_reference_data


def test_load_reference_data_requires_model_outputs(tmp_path):
    path = tmp_path / "reference.jsonl"
    pd.DataFrame(
        {
            "type": ["M"],
            "air_temperature_k": [300.0],
            "process_temperature_k": [310.0],
            "rotational_speed_rpm": [1500],
            "torque_nm": [40.0],
            "tool_wear_min": [100],
            "failure_probability": [0.4],
            "prediction": [0],
        }
    ).to_json(path, orient="records", lines=True)

    result = load_reference_data(path)

    assert "failure_probability" in result.columns
    assert "prediction" in result.columns


def test_load_prediction_data_requires_prediction_columns(tmp_path):
    path = tmp_path / "predictions.jsonl"
    pd.DataFrame({"prediction": [0]}).to_json(path, orient="records", lines=True)

    try:
        load_prediction_data(path)
    except ValueError as error:
        assert "Colonnes manquantes" in str(error)
    else:
        raise AssertionError("Une erreur de schéma était attendue")


def test_get_drift_summary_returns_count_and_share():
    summary = {
        "metrics": [
            {
                "metric_name": "DriftedColumnsCount",
                "value": {"count": 2, "share": 0.25},
            }
        ]
    }

    assert monitoring.get_drift_summary(summary) == (2, 0.25)


def test_get_drift_summary_rejects_missing_metric():
    with pytest.raises(RuntimeError, match="DriftedColumnsCount"):
        monitoring.get_drift_summary({"metrics": []})


def test_generate_report_writes_reports_and_github_outputs(tmp_path, monkeypatch):
    reference = pd.DataFrame(
        {
            "type": ["L"],
            "air_temperature_k": [300.0],
            "process_temperature_k": [310.0],
            "rotational_speed_rpm": [1500],
            "torque_nm": [40.0],
            "tool_wear_min": [100],
            "failure_probability": [0.2],
            "prediction": [0],
        }
    )
    predictions = reference.assign(threshold=0.5)
    reference_path = tmp_path / "reference.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    reference.to_json(reference_path, orient="records", lines=True)
    predictions.to_json(predictions_path, orient="records", lines=True)
    github_output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(github_output))

    class FakeDataset:
        @classmethod
        def from_pandas(cls, data, data_definition):
            return data

    class FakeResult:
        def dict(self):
            return {
                "metrics": [
                    {
                        "metric_name": "DriftedColumnsCount",
                        "value": {"count": 1, "share": 0.5},
                    }
                ]
            }

        def save_html(self, path):
            path.write_text("html", encoding="utf-8")

        def save_json(self, path):
            path.write_text("{}", encoding="utf-8")

    class FakeReport:
        def __init__(self, presets):
            self.presets = presets

        def run(self, current, reference):
            return FakeResult()

    monkeypatch.setattr(monitoring, "Dataset", FakeDataset)
    monkeypatch.setattr(monitoring, "Report", FakeReport)

    assert monitoring.generate_report(
        reference_path, predictions_path, tmp_path / "reports"
    )
    assert (tmp_path / "reports" / "data_drift_report.html").exists()
    assert (tmp_path / "reports" / "data_drift_report.json").exists()
    assert (tmp_path / "reports" / "prediction_summary.json").exists()
    assert json.loads((tmp_path / "reports" / "drift_summary.json").read_text()) == {
        "drift_detected": True,
        "drifted_columns": 1,
        "drift_share": 0.5,
    }
    assert "drift_detected=true" in github_output.read_text()
