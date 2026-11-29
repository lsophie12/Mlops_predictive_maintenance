"""Prétraitement scikit-learn utilisé avant le modèle."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .feature_engineering import (
    ENGINEERED_FEATURES,
    RAW_FEATURES,
    create_features,
)


def validate_raw_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Vérifie que l'inférence reçoit exactement les six entrées attendues."""
    received_columns = list(df.columns)
    if set(received_columns) != set(RAW_FEATURES) or len(received_columns) != len(
        RAW_FEATURES
    ):
        missing = sorted(set(RAW_FEATURES) - set(received_columns))
        unexpected = sorted(set(received_columns) - set(RAW_FEATURES))
        raise ValueError(
            "Le schéma d'entrée doit contenir exactement les six features brutes. "
            f"Absentes : {missing}. Inattendues : {unexpected}."
        )
    return df.loc[:, RAW_FEATURES].copy()


def build_preprocessor(scale_numeric: bool = False) -> Pipeline:
    """Construit le préprocesseur commun à l'entraînement et à l'inférence."""
    numeric_transformer = (
        Pipeline([("scaler", StandardScaler())]) if scale_numeric else "passthrough"
    )
    column_transformer = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                ["type"],
            ),
            (
                "numerical",
                numeric_transformer,
                [
                    "air_temperature_k",
                    "process_temperature_k",
                    "rotational_speed_rpm",
                    "torque_nm",
                    "tool_wear_min",
                    *ENGINEERED_FEATURES,
                ],
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            (
                "validate_raw_schema",
                FunctionTransformer(validate_raw_schema, validate=False),
            ),
            (
                "feature_engineering",
                FunctionTransformer(
                    create_features,
                    kw_args={"features": ENGINEERED_FEATURES},
                    validate=False,
                ),
            ),
            ("column_transformer", column_transformer),
        ]
    )
