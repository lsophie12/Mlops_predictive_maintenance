"""Sauvegarde et chargement des artefacts de l'entraînement."""

import hashlib
import json
import pickle
from pathlib import Path

import pandas as pd


def dataset_sha256(path: str | Path) -> str:
    """Calcule l'empreinte SHA-256 du dataset utilisé."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as dataset_file:
        for chunk in iter(lambda: dataset_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model(model, path: str | Path) -> None:
    """Sérialise un pipeline scikit-learn dans un fichier local."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as model_file:
        pickle.dump(model, model_file)


def load_model(path: str | Path):
    """Recharge un pipeline précédemment sauvegardé."""
    with Path(path).open("rb") as model_file:
        return pickle.load(model_file)


def save_metadata(metadata: dict, path: str | Path) -> None:
    """Sauvegarde les informations de reproductibilité au format JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def save_monitoring_reference(
    features: pd.DataFrame,
    probabilities,
    threshold: float,
    path: str | Path,
) -> None:
    """Sauvegarde les entrées et sorties de validation pour le monitoring."""
    reference = features.copy()
    reference["failure_probability"] = probabilities
    reference["prediction"] = (reference["failure_probability"] >= threshold).astype(
        "int8"
    )
    reference["threshold"] = threshold
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    reference.to_json(destination, orient="records", lines=True)
