from mlops_predictive_maintenance.tracking import _flatten_metrics


def test_flatten_metrics_adds_prefix_and_keeps_numeric_values():
    metrics = {"average_precision": 0.8, "threshold": 0.4, "label": "validation"}

    assert _flatten_metrics(metrics, "validation") == {
        "validation_average_precision": 0.8,
        "validation_threshold": 0.4,
    }
