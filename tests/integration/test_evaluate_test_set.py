import pandas as pd

from mlops_predictive_maintenance.evaluation import evaluate_test_set
from mlops_predictive_maintenance.training import build_pipeline


def test_final_evaluation_uses_a_fixed_threshold():
    X = pd.DataFrame(
        {
            "type": ["L", "M", "H", "L", "M", "H"],
            "air_temperature_k": [300, 301, 302, 303, 304, 305],
            "process_temperature_k": [310, 311, 312, 313, 314, 315],
            "rotational_speed_rpm": [1000, 1100, 1200, 1300, 1400, 1500],
            "torque_nm": [40, 45, 50, 55, 60, 65],
            "tool_wear_min": [10, 20, 30, 40, 50, 60],
        }
    )
    y = pd.Series([0, 0, 1, 0, 1, 1], dtype="int8")
    model = build_pipeline("random_forest", {"n_estimators": 10})
    model.fit(X, y)

    metrics = evaluate_test_set(model, X, y, threshold=0.4)

    assert metrics["threshold"] == 0.4
    assert 0 <= metrics["average_precision"] <= 1
    assert 0 <= metrics["f2"] <= 1
