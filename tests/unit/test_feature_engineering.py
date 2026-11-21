import numpy as np
import pandas as pd
import pytest

from mlops_predictive_maintenance.feature_engineering import create_features


@pytest.fixture
def raw_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "type": ["L", "M"],
            "air_temperature_k": [300.0, 301.0],
            "process_temperature_k": [310.0, 311.0],
            "rotational_speed_rpm": [600.0, 1200.0],
            "torque_nm": [100.0, 50.0],
            "tool_wear_min": [40.0, 10.0],
        }
    )


def test_create_features_calculates_expected_values(raw_data):
    result = create_features(raw_data)

    assert result.loc[0, "temp_diff"] == pytest.approx(10.0)
    assert result.loc[0, "power_w"] == pytest.approx(6283.1853)
    assert result.loc[0, "tool_wear_torque"] == pytest.approx(4000.0)


def test_create_features_does_not_mutate_input(raw_data):
    original = raw_data.copy(deep=True)

    create_features(raw_data)

    pd.testing.assert_frame_equal(raw_data, original)


def test_create_features_has_no_nan_or_infinite_values(raw_data):
    result = create_features(raw_data)
    numeric_values = result.select_dtypes(include="number").to_numpy()

    assert not np.isnan(numeric_values).any()
    assert np.isfinite(numeric_values).all()


def test_create_features_rejects_unknown_feature(raw_data):
    with pytest.raises(KeyError, match="Features inconnues"):
        create_features(raw_data, features=["unknown"])


def test_create_features_rejects_missing_input_column(raw_data):
    with pytest.raises(KeyError, match="Colonnes nécessaires absentes"):
        create_features(raw_data.drop(columns="torque_nm"))
