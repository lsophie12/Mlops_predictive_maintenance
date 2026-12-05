"""Génère des lots de prédictions fictifs pour tester le monitoring."""

import json
import random
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent
SAMPLE_SIZE = 200
RANDOM_STATE = 42
REFERENCE_PATH = (
    Path(__file__).parents[3] / "models" / "champion" / "monitoring_reference.jsonl"
)
API_FEATURES = [
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]


def load_reference_requests() -> list[dict]:
    """Extrait un échantillon des caractéristiques de référence."""
    with REFERENCE_PATH.open(encoding="utf-8") as reference_file:
        reference_requests = [
            {name: row[name] for name in API_FEATURES}
            for row in map(json.loads, reference_file)
        ]
    if len(reference_requests) < SAMPLE_SIZE:
        raise ValueError(f"La référence contient moins de {SAMPLE_SIZE} lignes.")
    return random.Random(RANDOM_STATE).sample(reference_requests, SAMPLE_SIZE)


def add_machine_ids(requests: list[dict], prefix: str) -> list[dict]:
    """Ajoute un identifiant unique à chaque requête envoyée à l'API."""
    return [
        {"machine_id": f"{prefix}-{index:03d}", **request}
        for index, request in enumerate(requests, start=1)
    ]


def build_drifted_requests(requests: list[dict]) -> list[dict]:
    """Décale les variables numériques pour créer un lot en dérive."""
    drifted_requests = []
    for request in requests:
        drifted_request = request.copy()
        drifted_request["air_temperature_k"] += 15
        drifted_request["process_temperature_k"] += 15
        drifted_request["rotational_speed_rpm"] *= 1.25
        drifted_request["torque_nm"] *= 1.25
        drifted_request["tool_wear_min"] += 50
        drifted_requests.append(drifted_request)
    return drifted_requests


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Écrit un lot de requêtes au format JSONL."""
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row) + "\n")


def main() -> None:
    reference_requests = load_reference_requests()
    no_drift_requests = add_machine_ids(reference_requests, "NO-DRIFT")
    drifted_requests = add_machine_ids(
        build_drifted_requests(reference_requests), "DRIFT"
    )

    write_jsonl(FIXTURE_DIR / "predictions_no_drift.jsonl", no_drift_requests)
    write_jsonl(FIXTURE_DIR / "predictions_drift.jsonl", drifted_requests)


if __name__ == "__main__":
    main()
