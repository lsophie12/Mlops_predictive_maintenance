"""Comparaison des modèles candidats sur l'ensemble de validation."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .evaluation import calculate_metrics, find_best_threshold
from .training import MODEL_NAMES, build_pipeline


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    parameters: dict[str, dict] | None = None,
    folds: int = 5,
    selected_features: list[str] | None = None,
) -> pd.DataFrame:
    """Compare les modèles avec une validation croisée stratifiée."""
    parameters = parameters or {}
    cross_validation = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=42,
    )
    results = []

    for model_name in sorted(MODEL_NAMES):
        pipeline = build_pipeline(
            model_name, parameters.get(model_name), selected_features
        )
        probabilities = cross_val_predict(
            pipeline,
            X_train,
            y_train,
            cv=cross_validation,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        validation_pipeline = build_pipeline(
            model_name, parameters.get(model_name), selected_features
        )
        validation_pipeline.fit(X_train, y_train)
        validation_probabilities = validation_pipeline.predict_proba(X_validation)[:, 1]
        results.append(
            {
                "model": model_name,
                "cv_average_precision": calculate_metrics(y_train, probabilities)[
                    "average_precision"
                ],
                "validation_average_precision": calculate_metrics(
                    y_validation, validation_probabilities
                )["average_precision"],
            }
        )

    return (
        pd.DataFrame(results)
        .sort_values(
            ["cv_average_precision", "validation_average_precision"], ascending=False
        )
        .reset_index(drop=True)
    )


def train_champion(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    parameters: dict[str, dict] | None = None,
    folds: int = 5,
    selected_features: list[str] | None = None,
):
    """Sélectionne le champion puis calcule son seuil F2 sur la validation."""
    results = compare_models(
        X_train,
        y_train,
        X_validation,
        y_validation,
        parameters,
        folds,
        selected_features,
    )
    champion_name = results.iloc[0]["model"]
    champion = build_pipeline(
        champion_name,
        (parameters or {}).get(champion_name),
        selected_features,
    )
    champion.fit(X_train, y_train)
    probabilities = champion.predict_proba(X_validation)[:, 1]
    threshold, _ = find_best_threshold(y_validation, probabilities)
    metrics = calculate_metrics(y_validation, probabilities, threshold)
    return champion_name, champion, threshold, metrics
