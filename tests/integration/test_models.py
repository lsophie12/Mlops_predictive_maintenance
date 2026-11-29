import pandas as pd
import pytest

from mlops_predictive_maintenance.training import build_pipeline


@pytest.fixture
def training_data() -> tuple[pd.DataFrame, pd.Series]:
    rows = []
    targets = []
    for index in range(60):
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
    return pd.DataFrame(rows), pd.Series(targets, dtype="int8")


@pytest.mark.parametrize(
    "model_name",
    ["logistic_regression", "random_forest", "xgboost"],
)
def test_model_pipeline_can_fit_and_predict(model_name, training_data):
    X, y = training_data
    pipeline = build_pipeline(
        model_name,
        {"n_estimators": 10} if model_name != "logistic_regression" else None,
    )

    pipeline.fit(X, y)
    probabilities = pipeline.predict_proba(X)

    assert probabilities.shape == (60, 2)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
