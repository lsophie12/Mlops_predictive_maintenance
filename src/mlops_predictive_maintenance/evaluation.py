"""Métriques et choix du seuil pour l'évaluation des modèles."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_best_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
    beta: float = 2,
) -> tuple[float, float]:
    """Retourne le seuil qui maximise F-beta sur les données de validation."""
    _, _, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        raise ValueError("Impossible de calculer un seuil avec ces probabilités.")

    scores = [
        fbeta_score(
            y_true,
            probabilities >= threshold,
            beta=beta,
            zero_division=0,
        )
        for threshold in thresholds
    ]
    best_index = int(np.argmax(scores))
    return float(thresholds[best_index]), float(scores[best_index])


def calculate_metrics(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Calcule les métriques principales à un seuil donné."""
    predictions = probabilities >= threshold
    return {
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f2": float(fbeta_score(y_true, predictions, beta=2, zero_division=0)),
        "threshold": float(threshold),
    }


def evaluate_test_set(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
) -> dict[str, float]:
    """Évalue le champion sur le test avec un seuil déjà fixé."""
    probabilities = model.predict_proba(X_test)[:, 1]
    return calculate_metrics(y_test, probabilities, threshold)
