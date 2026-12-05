"""Prétraitement scikit-learn utilisé avant le modèle."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .feature_engineering import (
    ENGINEERED_FEATURES,
    RAW_FEATURES,
    create_features,
    validate_selected_features,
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


def build_preprocessor(
    scale_numeric: bool = False,
    selected_features: list[str] | None = None,
) -> Pipeline:
    """Construit le préprocesseur avec les features demandées."""
    selected_features = validate_selected_features(selected_features)
    engineered_features = [
        feature for feature in selected_features if feature in ENGINEERED_FEATURES
    ]
    categorical_features = [
        feature for feature in selected_features if feature == "type"
    ]
    numerical_features = [feature for feature in selected_features if feature != "type"]
    transformers = []
    if categorical_features:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                categorical_features,
            )
        )
    if numerical_features:
        numeric_transformer = (
            Pipeline([("scaler", StandardScaler())]) if scale_numeric else "passthrough"
        )
        transformers.append(("numerical", numeric_transformer, numerical_features))
    column_transformer = ColumnTransformer(
        transformers=transformers,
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
                    kw_args={"features": engineered_features},
                    validate=False,
                ),
            ),
            ("column_transformer", column_transformer),
        ]
    )
