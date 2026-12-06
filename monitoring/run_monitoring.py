import argparse
import json
import os
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from mlops_predictive_maintenance.feature_engineering import (
    AVAILABLE_FEATURES,
    ENGINEERED_FEATURES,
    RAW_FEATURES,
    create_features,
)
from mlops_predictive_maintenance.training import load_dataset, rename_columns

MONITORING_COLUMNS = AVAILABLE_FEATURES

NUMERICAL_COLUMNS = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    *ENGINEERED_FEATURES,
]

CATEGORICAL_COLUMNS = ["type"]

DATA_DEFINITION = DataDefinition(
    numerical_columns=NUMERICAL_COLUMNS,
    categorical_columns=CATEGORICAL_COLUMNS,
)


def load_monitoring_data(
    path: str | Path,
    *,
    sample_size: int | None = 5000,
) -> pd.DataFrame:
    """Charge les features d'un CSV de référence ou des logs JSON de l'API."""
    if str(path).endswith(".jsonl"):
        data = pd.read_json(path, lines=True)
    elif str(path).endswith(".json"):
        data = pd.read_json(path)
    else:
        data = rename_columns(load_dataset(path))

    if not set(RAW_FEATURES).issubset(data.columns):
        data = _extract_api_log_payloads(data)

    missing_columns = set(RAW_FEATURES) - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"Colonnes brutes manquantes pour le monitoring : {sorted(missing_columns)}"
        )

    data = create_features(data.loc[:, RAW_FEATURES])
    if sample_size is not None:
        if sample_size <= 0:
            raise ValueError("sample_size doit être positif ou None.")
        data = data.sample(n=min(sample_size, len(data)), random_state=42)
    return data.loc[:, MONITORING_COLUMNS].reset_index(drop=True)


def _extract_api_log_payloads(logs: pd.DataFrame) -> pd.DataFrame:
    """Extrait les prédictions JSON présentes dans les logs Cloud Run."""
    extracted = []
    for record in logs.to_dict(orient="records"):
        payload = record.get("jsonPayload")
        if isinstance(payload, dict):
            candidate = payload
        else:
            text_payload = record.get("textPayload", "")
            try:
                candidate = json.loads(text_payload)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(candidate, dict):
                continue
        if set(RAW_FEATURES).issubset(candidate):
            extracted.append(candidate)

    if not extracted:
        raise ValueError(
            "Aucune requête API exploitable dans les logs : "
            f"les colonnes attendues sont {RAW_FEATURES}."
        )
    return pd.DataFrame(extracted)


load_reference_data = load_monitoring_data
load_current_data = load_monitoring_data


def get_drift_summary(data_drift_dict: dict) -> tuple[int, float]:
    """Retourne le nombre et la proportion de colonnes en dérive."""
    for metric in data_drift_dict.get("metrics", []):
        if metric.get("metric_name", "").startswith("DriftedColumnsCount"):
            value = metric["value"]
            return int(value["count"]), float(value["share"])
    raise RuntimeError("La métrique DriftedColumnsCount est introuvable.")


def generate_report(
    reference_path: str | Path,
    current_path: str | Path,
    output_dir: str | Path = "reports",
    sample_size: int | None = 5000,
) -> bool:
    """Génère les rapports HTML et JSON de dérive."""
    reference_data = load_reference_data(reference_path, sample_size=sample_size)
    current_data = load_current_data(current_path, sample_size=sample_size)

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
    html_report_path = destination / "data_drift_report.html"
    json_report_path = destination / "data_drift_report.json"
    data_stability.save_html(str(html_report_path))
    data_stability.save_json(str(json_report_path))
    if not html_report_path.is_file() or not json_report_path.is_file():
        raise RuntimeError("Evidently n'a pas généré les rapports HTML et JSON.")

    drifted_columns, _drift_share = get_drift_summary(data_drift_dict)
    drift_detected = drifted_columns >= 1

    (destination / "monitoring_summary.json").write_text(
        json.dumps(
            {
                "reference_rows": len(reference_data),
                "current_rows": len(current_data),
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
        default="data/predictive_maintenance.csv",
        help="CSV S3 utilisé pour construire le jeu de référence",
    )
    parser.add_argument(
        "--current-path",
        default="data/api_logs.json",
        help="Logs JSON Cloud Run contenant les requêtes de l'API",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Dossier de sortie des rapports",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5000,
        help="Nombre maximal de lignes échantillonnées dans chaque jeu",
    )
    args = parser.parse_args()
    generate_report(
        args.reference_path,
        args.current_path,
        args.output_dir,
        args.sample_size,
    )


if __name__ == "__main__":
    main()
