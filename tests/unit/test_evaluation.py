import numpy as np
import pandas as pd
import pytest

from mlops_predictive_maintenance.evaluation import (
    calculate_metrics,
    find_best_threshold,
)


def test_find_best_threshold_returns_a_threshold_with_best_f2():
    y_true = pd.Series([0, 0, 0, 1, 1, 1])
    probabilities = np.array([0.05, 0.20, 0.40, 0.55, 0.70, 0.90])

    threshold, f2 = find_best_threshold(y_true, probabilities)

    assert 0 <= threshold <= 1
    assert f2 == pytest.approx(1.0)


def test_calculate_metrics_returns_expected_keys():
    y_true = pd.Series([0, 0, 0, 1, 1, 1])
    probabilities = np.array([0.05, 0.20, 0.40, 0.55, 0.70, 0.90])

    metrics = calculate_metrics(y_true, probabilities, threshold=0.5)

    assert set(metrics) == {
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "f2",
        "threshold",
    }
    assert metrics["threshold"] == 0.5
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
