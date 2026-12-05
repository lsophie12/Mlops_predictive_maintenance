import sys
import types
from types import SimpleNamespace

import pytest

from mlops_predictive_maintenance import promotion


def _install_fake_mlflow(monkeypatch, challenger, champion, metrics):
    class FakeMlflowException(Exception):
        pass

    class FakeClient:
        def get_model_version_by_alias(self, name, alias):
            if alias == "challenger":
                return challenger
            if champion is None:
                raise FakeMlflowException("Champion absent")
            return champion

        def get_run(self, run_id):
            return SimpleNamespace(data=SimpleNamespace(metrics=metrics[run_id]))

        def set_registered_model_alias(self, **kwargs):
            calls.append(kwargs)

    calls = []
    fake_mlflow = types.ModuleType("mlflow")
    fake_mlflow.MlflowClient = FakeClient
    fake_mlflow.set_tracking_uri = lambda uri: None
    fake_exceptions = types.ModuleType("mlflow.exceptions")
    fake_exceptions.MlflowException = FakeMlflowException
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.exceptions", fake_exceptions)
    return calls


def test_first_challenger_becomes_champion(monkeypatch):
    challenger = SimpleNamespace(version=3, run_id="challenger-run")
    calls = _install_fake_mlflow(monkeypatch, challenger, None, {})

    assert promotion.promote_challenger_if_better() is True
    assert calls == [
        {
            "name": "predictive-maintenance",
            "alias": "champion",
            "version": 3,
        }
    ]


def test_challenger_is_promoted_when_all_metrics_are_better_or_equal(monkeypatch):
    challenger = SimpleNamespace(version=4, run_id="challenger-run")
    champion = SimpleNamespace(version=3, run_id="champion-run")
    metrics = {
        "challenger-run": {
            "test_f2": 0.8,
            "test_average_precision": 0.9,
            "test_recall": 0.85,
        },
        "champion-run": {
            "test_f2": 0.7,
            "test_average_precision": 0.9,
            "test_recall": 0.8,
        },
    }
    calls = _install_fake_mlflow(monkeypatch, challenger, champion, metrics)

    assert promotion.promote_challenger_if_better() is True
    assert calls[0]["version"] == 4


def test_challenger_is_rejected_when_a_metric_is_lower(monkeypatch):
    challenger = SimpleNamespace(version=4, run_id="challenger-run")
    champion = SimpleNamespace(version=3, run_id="champion-run")
    metrics = {
        "challenger-run": {
            "test_f2": 0.6,
            "test_average_precision": 0.9,
            "test_recall": 0.85,
        },
        "champion-run": {
            "test_f2": 0.7,
            "test_average_precision": 0.9,
            "test_recall": 0.8,
        },
    }
    calls = _install_fake_mlflow(monkeypatch, challenger, champion, metrics)

    assert promotion.promote_challenger_if_better() is False
    assert calls == []


def test_promotion_fails_when_a_metric_is_missing(monkeypatch):
    challenger = SimpleNamespace(version=4, run_id="challenger-run")
    champion = SimpleNamespace(version=3, run_id="champion-run")
    metrics = {
        "challenger-run": {"test_f2": 0.8, "test_recall": 0.85},
        "champion-run": {
            "test_f2": 0.7,
            "test_average_precision": 0.9,
            "test_recall": 0.8,
        },
    }
    _install_fake_mlflow(monkeypatch, challenger, champion, metrics)

    with pytest.raises(ValueError, match="test_average_precision"):
        promotion.promote_challenger_if_better()
