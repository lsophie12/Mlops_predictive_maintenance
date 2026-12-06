"""Envoie un lot de requêtes JSONL à l'API de prédiction."""

import argparse
import json
from pathlib import Path

import requests


def send_batch(
    fixture_path: str | Path,
    api_url: str,
    timeout: float = 60,
) -> int:
    """Envoie toutes les requêtes d'un fichier JSONL et retourne leur nombre."""
    sent_count = 0
    endpoint = f"{api_url.rstrip('/')}/predict"

    with Path(fixture_path).open(encoding="utf-8") as fixture_file:
        for line_number, line in enumerate(fixture_file, start=1):
            if not line.strip():
                continue

            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"JSON invalide ligne {line_number} : {error}"
                ) from error

            response = requests.post(endpoint, json=payload, timeout=timeout)
            response.raise_for_status()
            sent_count += 1

    return sent_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Envoyer un lot JSONL à l'API de maintenance prédictive"
    )
    parser.add_argument("fixture_path", type=Path)
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000",
        help="URL de base de l'API",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60,
        help="Délai maximal en secondes pour chaque requête",
    )
    args = parser.parse_args()

    sent_count = send_batch(args.fixture_path, args.api_url, args.timeout)
    print(f"{sent_count} prédictions envoyées.")


if __name__ == "__main__":
    main()
