import pandas as pd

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
