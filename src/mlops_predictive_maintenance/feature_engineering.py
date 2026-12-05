"""Feature engineering partagé entre l'entraînement et l'inférence."""

from collections.abc import Iterable

import numpy as np
import pandas as pd

RAW_FEATURES = [
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]

ENGINEERED_FEATURES = ["temp_diff", "power_w", "tool_wear_torque"]
AVAILABLE_FEATURES = [*RAW_FEATURES, *ENGINEERED_FEATURES]


def add_temp_diff(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute l'écart entre les températures de process et de l'air."""
    result = df.copy()
    result["temp_diff"] = result["process_temperature_k"] - result["air_temperature_k"]
    return result


def add_power(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la puissance mécanique calculée en watts."""
    result = df.copy()
    result["power_w"] = (
        result["torque_nm"] * result["rotational_speed_rpm"] * 2 * np.pi / 60
    )
    return result


def add_tool_wear_torque(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute l'interaction entre l'usure de l'outil et le couple."""
    result = df.copy()
    result["tool_wear_torque"] = result["tool_wear_min"] * result["torque_nm"]
    return result


FEATURE_FUNCTIONS = {
    "temp_diff": add_temp_diff,
    "power_w": add_power,
    "tool_wear_torque": add_tool_wear_torque,
}


def create_features(
    df: pd.DataFrame, features: Iterable[str] | None = None
) -> pd.DataFrame:
    """Retourne une copie de ``df`` avec les features dérivées demandées.

    Les fonctions sont appliquées dans l'ordre fourni. Cette propriété permet
    de conserver exactement le même calcul côté entraînement et côté API.
    """
    selected_features = list(ENGINEERED_FEATURES if features is None else features)
    unknown_features = set(selected_features) - set(FEATURE_FUNCTIONS)
    if unknown_features:
        raise KeyError(f"Features inconnues : {sorted(unknown_features)}")

    required_columns = {
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
    }
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise KeyError(f"Colonnes nécessaires absentes : {sorted(missing_columns)}")

    result = df.copy()
    for feature_name in selected_features:
        result = FEATURE_FUNCTIONS[feature_name](result)
    return result


def validate_selected_features(features: Iterable[str] | None = None) -> list[str]:
    """Valide et normalise la liste des features utilisées par le modèle."""
    selected_features = list(AVAILABLE_FEATURES if features is None else features)
    if not selected_features:
        raise ValueError("Au moins une feature doit être sélectionnée.")
    unknown_features = set(selected_features) - set(AVAILABLE_FEATURES)
    if unknown_features:
        raise KeyError(f"Features inconnues : {sorted(unknown_features)}")
    if len(selected_features) != len(set(selected_features)):
        raise ValueError("La liste des features ne doit pas contenir de doublons.")
    return selected_features
