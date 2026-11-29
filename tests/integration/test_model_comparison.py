import pandas as pd
import pytest

from mlops_predictive_maintenance.model_comparison import (
    compare_models,
    train_champion,
)


@pytest.fixture
def dataset() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    rows = []
    targets = []
    for index in range(100):
        rows.append(
            {
                "type": ["L", "M", "H"][index % 3],
                "air_temperature_k": 300 + index % 5,
                "process_temperature_k": 310 + index % 5,
                "rotational_speed_rpm": 1000 + index,
                "torque_nm": 40 + index % 10,
                "tool_wear_min": index,
            }
        )
        targets.append(int(index % 5 == 0))
    X = pd.DataFrame(rows)
    y = pd.Series(targets, dtype="int8")
    return X.iloc[:80], y.iloc[:80], X.iloc[80:], y.iloc[80:]


@pytest.fixture
def small_parameters() -> dict[str, dict]:
    return {
        "random_forest": {"n_estimators": 10},
        "xgboost": {"n_estimators": 10},
    }


def test_compare_models_returns_cross_validation_metrics(dataset, small_parameters):
    X_train, y_train, X_validation, y_validation = dataset

    results = compare_models(
        X_train,
        y_train,
        X_validation,
        y_validation,
        small_parameters,
    )

    assert len(results) == 3
    assert set(results["model"]) == {"logistic_regression", "random_forest", "xgboost"}
    assert list(results.columns) == [
        "model",
        "cv_average_precision",
        "validation_average_precision",
    ]
    assert results["cv_average_precision"].between(0, 1).all()


def test_train_champion_returns_one_model_and_one_threshold(dataset, small_parameters):
    X_train, y_train, X_validation, y_validation = dataset

    champion_name, champion, threshold, metrics = train_champion(
        X_train,
        y_train,
        X_validation,
        y_validation,
        small_parameters,
    )

    assert champion_name in {"logistic_regression", "random_forest", "xgboost"}
    assert hasattr(champion, "predict_proba")
    assert 0 <= threshold <= 1
    assert metrics["threshold"] == threshold
