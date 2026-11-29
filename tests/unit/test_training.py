import pandas as pd
import pytest

from mlops_predictive_maintenance.feature_engineering import RAW_FEATURES
from mlops_predictive_maintenance.training import (
    prepare_dataset,
    rename_columns,
    split_dataset,
)


@pytest.fixture
def raw_dataset() -> pd.DataFrame:
    rows = []
    for index in range(100):
        rows.append(
            {
                "UDI": index,
                "Product ID": f"P{index:04d}",
                "Type": ["L", "M", "H"][index % 3],
                "Air temperature [K]": 300 + index % 5,
                "Process temperature [K]": 310 + index % 5,
                "Rotational speed [rpm]": 1000 + index,
                "Torque [Nm]": 40 + index % 10,
                "Tool wear [min]": index,
                "Target": int(index % 10 == 0),
                "Failure Type": "No Failure",
            }
        )
    return pd.DataFrame(rows)


def test_prepare_dataset_returns_raw_features_and_binary_target(raw_dataset):
    X, y = prepare_dataset(raw_dataset)

    assert list(X.columns) == RAW_FEATURES
    assert set(y.unique()) == {0, 1}
    assert len(X) == len(y) == 100


def test_rename_columns_uses_internal_schema(raw_dataset):
    renamed = rename_columns(raw_dataset)

    assert "Type" not in renamed.columns
    assert "type" in renamed.columns
    assert "Target" not in renamed.columns
    assert "failure" in renamed.columns


def test_split_dataset_has_expected_sizes_and_no_overlap(raw_dataset):
    X_train, X_validation, X_test, _, _, _ = split_dataset(raw_dataset)

    assert len(X_train) == 60
    assert len(X_validation) == 20
    assert len(X_test) == 20
    assert set(X_train.index).isdisjoint(X_validation.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_validation.index).isdisjoint(X_test.index)


def test_split_dataset_is_reproducible(raw_dataset):
    first = split_dataset(raw_dataset)
    second = split_dataset(raw_dataset)

    assert first[0].index.tolist() == second[0].index.tolist()
    assert first[1].index.tolist() == second[1].index.tolist()
    assert first[2].index.tolist() == second[2].index.tolist()


def test_prepare_dataset_rejects_missing_column(raw_dataset):
    with pytest.raises(KeyError, match="Colonnes nécessaires absentes"):
        prepare_dataset(raw_dataset.drop(columns="Torque [Nm]"))
