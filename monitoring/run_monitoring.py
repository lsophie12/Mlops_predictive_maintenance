import argparse
import json
import os
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from mlops_predictive_maintenance.feature_engineering import RAW_FEATURES
from mlops_predictive_maintenance.training import load_dataset, rename_columns

MONITORING_COLUMNS = [*RAW_FEATURES, "failure_probability", "prediction"]

NUMERICAL_COLUMNS = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "failure_probability",
]

CATEGORICAL_COLUMNS = ["type", "prediction"]

DATA_DEFINITION = DataDefinition(
    numerical_columns=NUMERICAL_COLUMNS,
    categorical_columns=CATEGORICAL_COLUMNS,
)


def load_reference_data(path: str | Path) -> pd.DataFrame:
    """Charge le jeu de référence du monitoring, issu du jeu de validation."""
    if str(path).endswith(".jsonl"):
        data = pd.read_json(path, lines=True)
    else:
        data = rename_columns(load_dataset(path))

    missing_columns = set(MONITORING_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(
            "Colonnes manquantes dans le jeu de référence : "
            f"{sorted(missing_columns)}"
        )
    return data.loc[:, MONITORING_COLUMNS]


def load_prediction_data(path: str | Path) -> pd.DataFrame:
    """Charge les données du batch de prédictions pour le monitoring."""
    data = pd.read_json(path, lines=True)
    if data.empty:
        raise ValueError("Le fichier de prédictions est vide.")

    required_columns = [*MONITORING_COLUMNS, "threshold"]
    missing_columns = set(required_columns) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Colonnes manquantes dans les logs : {missing_columns}")
    return data.loc[:, MONITORING_COLUMNS]


def get_drift_summary(data_drift_dict: dict) -> tuple[int, float]:
    """Retourne le nombre et la proportion de colonnes en dérive."""
    for metric in data_drift_dict.get("metrics", []):
        if metric.get("metric_name", "").startswith("DriftedColumnsCount"):
            value = metric["value"]
            return int(value["count"]), float(value["share"])
    raise RuntimeError("La métrique DriftedColumnsCount est introuvable.")


def generate_report(
    reference_path: str | Path,
    predictions_path: str | Path,
    output_dir: str | Path = "reports",
) -> bool:
    """Génère les rapports HTML et JSON de dérive."""
    reference_data = load_reference_data(reference_path)
    current_data = load_prediction_data(predictions_path)

    parsed_reference = Dataset.from_pandas(
        reference_data,
        data_definition=DATA_DEFINITION,
    )
    parsed_current = Dataset.from_pandas(
        current_data,
        data_definition=DATA_DEFINITION,
    )

    report = Report([DataDriftPreset(columns=MONITORING_COLUMNS)])
    data_stability = report.run(parsed_current, parsed_reference)
    data_drift_dict = data_stability.dict()

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    data_stability.save_html(destination / "data_drift_report.html")
    data_stability.save_json(destination / "data_drift_report.json")

    drifted_columns, _drift_share = get_drift_summary(data_drift_dict)
    drift_detected = drifted_columns >= 1

    (destination / "prediction_summary.json").write_text(
        json.dumps(
            {
                "total_predictions": len(current_data),
                "average_failure_probability": float(
                    current_data["failure_probability"].mean()
                ),
                "positive_prediction_rate": float(current_data["prediction"].mean()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (destination / "drift_summary.json").write_text(
        json.dumps(
            {
                "drift_detected": drift_detected,
                "drifted_columns": drifted_columns,
                "drift_share": _drift_share,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    github_output = os.getenv("GITHUB_OUTPUT")
    if github_output:
        with Path(github_output).open("a", encoding="utf-8") as output_file:
            output_file.write(f"drifted_columns={drifted_columns}\n")
            output_file.write(f"drift_share={_drift_share:.6f}\n")
            output_file.write(f"drift_detected={str(drift_detected).lower()}\n")

    print(f"Dérive détectée : {drift_detected} ({drifted_columns} variable(s))")
    return drift_detected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Générer un rapport de dérive Evidently"
    )
    parser.add_argument(
        "--reference-path",
        default="models/champion/monitoring_reference.jsonl",
        help="Jeu de référence avec les features et sorties de validation",
    )
    parser.add_argument(
        "--predictions-path",
        default="reports/predictions.jsonl",
        help="Logs JSONL des prédictions API",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Dossier de sortie des rapports",
    )
    args = parser.parse_args()
    generate_report(
        args.reference_path,
        args.predictions_path,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
