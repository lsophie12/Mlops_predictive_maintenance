"""Préparation reproductible des données pour l'entraînement."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .artifacts import (
    dataset_sha256,
    save_metadata,
    save_model,
    save_monitoring_reference,
)
from .evaluation import calculate_metrics, evaluate_test_set, find_best_threshold
from .feature_engineering import RAW_FEATURES, validate_selected_features
from .preprocessing import build_preprocessor
from .tracking import log_training_run

RANDOM_STATE = 42
TARGET_COLUMN = "failure"
MODEL_NAMES = {"logistic_regression", "random_forest", "xgboost"}
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")
DATASET_VERSION = os.getenv("DATASET_VERSION", "v1")

RENAME_COLUMNS = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Target": "failure",
    "Failure Type": "failure_type",
}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Charge le dataset depuis un fichier CSV."""
    return pd.read_csv(path)


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Renomme les colonnes du dataset selon le schéma interne."""
    return df.rename(columns=RENAME_COLUMNS)


def prepare_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Retourne les six entrées brutes et la cible."""
    renamed = rename_columns(df)
    required_columns = {*RAW_FEATURES, TARGET_COLUMN}
    missing_columns = required_columns - set(renamed.columns)
    if missing_columns:
        raise KeyError(f"Colonnes nécessaires absentes : {sorted(missing_columns)}")

    X = renamed.loc[:, RAW_FEATURES].copy()
    y = renamed.loc[:, TARGET_COLUMN].astype("int8").copy()
    if not y.isin([0, 1]).all():
        raise ValueError(
            "La cible failure doit être binaire et contenir uniquement 0 ou 1."
        )
    return X, y


def split_dataset(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Effectue un split stratifié train/validation/test reproductible."""
    if not 0 < test_size < 1 or not 0 < validation_size < 1:
        raise ValueError("test_size et validation_size doivent être entre 0 et 1.")
    if test_size + validation_size >= 1:
        raise ValueError(
            "La somme de test_size et validation_size doit être inférieure à 1."
        )

    X, y = prepare_dataset(df)
    X_development, X_test, y_development, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    validation_fraction = validation_size / (1 - test_size)
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_development,
        y_development,
        test_size=validation_fraction,
        stratify=y_development,
        random_state=random_state,
    )
    return X_train, X_validation, X_test, y_train, y_validation, y_test


def build_model(model_name: str, parameters: dict | None = None):
    """Construit un modèle candidat avec des paramètres reproductibles."""
    parameters = parameters or {}
    common_parameters = {"random_state": RANDOM_STATE, **parameters}

    if model_name == "logistic_regression":
        defaults = {"class_weight": "balanced", "max_iter": 1000}
        return LogisticRegression(**{**defaults, **common_parameters})
    if model_name == "random_forest":
        defaults = {"class_weight": "balanced", "n_estimators": 200, "n_jobs": -1}
        return RandomForestClassifier(**{**defaults, **common_parameters})
    if model_name == "xgboost":
        defaults = {
            "eval_metric": "logloss",
            "n_estimators": 200,
            "n_jobs": -1,
        }
        return XGBClassifier(**{**defaults, **common_parameters})
    raise ValueError(
        f"Modèle inconnu : {model_name}. Choisir parmi {sorted(MODEL_NAMES)}."
    )


def build_pipeline(
    model_name: str,
    parameters: dict | None = None,
    selected_features: list[str] | None = None,
) -> Pipeline:
    """Construit le pipeline de prétraitement et de classification."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    scale_numeric=model_name == "logistic_regression",
                    selected_features=selected_features,
                ),
            ),
            ("model", build_model(model_name, parameters)),
        ]
    )


def train_one_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    parameters: dict | None = None,
    selected_features: list[str] | None = None,
):
    """Entraîne un modèle et choisit son seuil F2 sur la validation."""
    model = build_pipeline(model_name, parameters, selected_features)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_validation)[:, 1]
    threshold, _ = find_best_threshold(y_validation, probabilities)
    metrics = calculate_metrics(y_validation, probabilities, threshold)
    return model, threshold, metrics


def run_training(
    data_path: str | Path,
    model_name: str = "all",
    folds: int = 5,
    output_dir: str | Path | None = None,
    experiment_name: str = "predictive-maintenance",
    tracking_uri: str | None = None,
    register_alias: str = "champion",
    selected_features: list[str] | None = None,
    parameters: dict[str, dict] | None = None,
):
    """Entraîne le modèle demandé, l'évalue et l'enregistre dans MLflow."""
    selected_features = validate_selected_features(selected_features)
    data = load_dataset(data_path)
    X_train, X_validation, X_test, y_train, y_validation, y_test = split_dataset(data)

    if model_name == "all":
        from .model_comparison import train_champion

        champion_name, model, threshold, validation_metrics = train_champion(
            X_train,
            y_train,
            X_validation,
            y_validation,
            folds=folds,
            parameters=parameters,
            selected_features=selected_features,
        )
    else:
        champion_name = model_name
        model, threshold, validation_metrics = train_one_model(
            model_name,
            X_train,
            y_train,
            X_validation,
            y_validation,
            parameters=(parameters or {}).get(model_name, parameters),
            selected_features=selected_features,
        )

    test_metrics = evaluate_test_set(model, X_test, y_test, threshold)
    result = {
        "model": champion_name,
        "threshold": threshold,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }
    if register_alias not in {"champion", "challenger"}:
        raise ValueError("register_alias doit être 'champion' ou 'challenger'.")

    if output_dir is not None:
        output_path = Path(output_dir)
        save_model(model, output_path / f"{register_alias}_model.pkl")
        validation_probabilities = model.predict_proba(X_validation)[:, 1]
        save_monitoring_reference(
            X_validation,
            validation_probabilities,
            threshold,
            output_path / "monitoring_reference.jsonl",
        )
        save_metadata(
            {
                **result,
                "data_path": str(data_path),
                "dataset_sha256": dataset_sha256(data_path),
                "random_state": RANDOM_STATE,
                "folds": folds,
                "model_version": MODEL_VERSION,
                "dataset_version": DATASET_VERSION,
                "register_alias": register_alias,
                "features": selected_features,
                "parameters": parameters or {},
            },
            output_path / "training_metadata.json",
        )
    log_training_run(
        model,
        result,
        data_path,
        folds=folds,
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        register_alias=register_alias,
        selected_features=selected_features,
        parameters=parameters or {},
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entraîner un modèle de maintenance prédictive"
    )
    parser.add_argument(
        "--data-path",
        default="data/predictive_maintenance.csv",
        help="Chemin vers le dataset CSV",
    )
    parser.add_argument(
        "--model",
        choices=["all", *sorted(MODEL_NAMES)],
        default="all",
        help="Modèle à entraîner ou comparaison des trois modèles",
    )
    parser.add_argument(
        "--folds", type=int, default=5, help="Nombre de folds stratifiés"
    )
    parser.add_argument(
        "--output-dir",
        help="Dossier où sauvegarder le pipeline champion et ses métadonnées",
    )
    parser.add_argument(
        "--experiment-name",
        default="predictive-maintenance",
        help="Nom de l'expérience MLflow",
    )
    parser.add_argument(
        "--tracking-uri",
        help="URI du tracking store MLflow, ou MLFLOW_TRACKING_URI",
    )
    parser.add_argument(
        "--register-alias",
        choices=["champion", "challenger"],
        default="champion",
        help="Alias MLflow à affecter au modèle entraîné",
    )
    parser.add_argument(
        "--features",
        default=",".join(validate_selected_features()),
        help="Features séparées par des virgules",
    )
    parser.add_argument(
        "--parameters",
        default="{}",
        help="Hyperparamètres JSON pour le modèle demandé",
    )
    args = parser.parse_args()

    selected_features = [
        feature.strip() for feature in args.features.split(",") if feature.strip()
    ]
    parsed_parameters = json.loads(args.parameters)
    parameters = (
        parsed_parameters
        if any(model_name in parsed_parameters for model_name in MODEL_NAMES)
        else {args.model: parsed_parameters}
    )

    result = run_training(
        args.data_path,
        args.model,
        args.folds,
        args.output_dir,
        args.experiment_name,
        args.tracking_uri,
        args.register_alias,
        selected_features=selected_features,
        parameters=parameters,
    )
    print(result)


if __name__ == "__main__":
    main()
