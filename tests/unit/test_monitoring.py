import json
from pathlib import Path

import pandas as pd
import pytest

import monitoring.run_monitoring as monitoring
from monitoring.run_monitoring import load_current_data, load_reference_data


def test_load_reference_data_loads_features(tmp_path):
    path = tmp_path / "reference.jsonl"
    pd.DataFrame(
        {
            "type": ["M"],
            "air_temperature_k": [300.0],
            "process_temperature_k": [310.0],
            "rotational_speed_rpm": [1500],
            "torque_nm": [40.0],
            "tool_wear_min": [100],
        }
    ).to_json(path, orient="records", lines=True)

    result = load_reference_data(path)

    assert list(result.columns) == monitoring.MONITORING_COLUMNS
    assert "temp_diff" in result
    assert "power_w" in result
    assert "tool_wear_torque" in result


def test_load_current_data_reads_csv(tmp_path):
    path = tmp_path / "current.csv"
    pd.DataFrame(
        {
            "Type": ["M"],
            "Air temperature [K]": [300.0],
            "Process temperature [K]": [310.0],
            "Rotational speed [rpm]": [1500],
            "Torque [Nm]": [40.0],
            "Tool wear [min]": [100],
        }
    ).to_csv(path, index=False)

    result = load_current_data(path)
    assert list(result.columns) == monitoring.MONITORING_COLUMNS


def test_load_monitoring_data_limits_sample_size(tmp_path):
    path = tmp_path / "current.csv"
    pd.DataFrame(
        {
            "Type": ["M"] * 5,
            "Air temperature [K]": [300.0] * 5,
            "Process temperature [K]": [310.0] * 5,
            "Rotational speed [rpm]": [1500] * 5,
            "Torque [Nm]": [40.0] * 5,
            "Tool wear [min]": [100] * 5,
        }
    ).to_csv(path, index=False)

    result = monitoring.load_monitoring_data(path, sample_size=2)

    assert len(result) == 2


def test_load_monitoring_data_extracts_api_logs(tmp_path):
    path = tmp_path / "api_logs.json"
    path.write_text(
        json.dumps(
            [
                {
                    "textPayload": json.dumps(
                        {
                            "machine_id": "M001",
                            "type": "M",
                            "air_temperature_k": 300.0,
                            "process_temperature_k": 310.0,
                            "rotational_speed_rpm": 1500,
                            "torque_nm": 40.0,
                            "tool_wear_min": 100,
                        }
                    )
                }
            ]
        ),
        encoding="utf-8",
    )

    result = monitoring.load_monitoring_data(path)

    assert len(result) == 1
    assert list(result.columns) == monitoring.MONITORING_COLUMNS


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
        }
    )
    current = reference.copy()
    reference_path = tmp_path / "reference.jsonl"
    current_path = tmp_path / "current.jsonl"
    reference.to_json(reference_path, orient="records", lines=True)
    current.to_json(current_path, orient="records", lines=True)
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
            Path(path).write_text("html", encoding="utf-8")

        def save_json(self, path):
            Path(path).write_text("{}", encoding="utf-8")

    class FakeReport:
        def __init__(self, presets):
            self.presets = presets

        def run(self, current, reference):
            return FakeResult()

    monkeypatch.setattr(monitoring, "Dataset", FakeDataset)
    monkeypatch.setattr(monitoring, "Report", FakeReport)

    assert monitoring.generate_report(
        reference_path, current_path, tmp_path / "reports"
    )
    assert (tmp_path / "reports" / "data_drift_report.html").exists()
    assert (tmp_path / "reports" / "data_drift_report.json").exists()
    assert (tmp_path / "reports" / "monitoring_summary.json").exists()
    assert json.loads((tmp_path / "reports" / "drift_summary.json").read_text()) == {
        "drift_detected": True,
        "drifted_columns": 1,
        "drift_share": 0.5,
    }
    assert "drift_detected=true" in github_output.read_text()
