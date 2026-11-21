import pandas as pd
import pytest

from mlops_predictive_maintenance.preprocessing import (
    build_preprocessor,
    validate_raw_schema,
)


@pytest.fixture
def raw_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "type": ["L", "M", "H"],
            "air_temperature_k": [300.0, 301.0, 302.0],
            "process_temperature_k": [310.0, 311.0, 312.0],
            "rotational_speed_rpm": [600.0, 1200.0, 900.0],
            "torque_nm": [100.0, 50.0, 80.0],
            "tool_wear_min": [40.0, 10.0, 20.0],
        }
    )


def test_preprocessor_accepts_shuffled_raw_columns(raw_data):
    shuffled = raw_data[
        [
            "torque_nm",
            "type",
            "tool_wear_min",
            "air_temperature_k",
            "rotational_speed_rpm",
            "process_temperature_k",
        ]
    ]

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(shuffled)

    assert transformed.shape == (3, 10)


def test_preprocessor_rejects_extra_or_missing_raw_columns(raw_data):
    with pytest.raises(ValueError, match="exactement les six features brutes"):
        validate_raw_schema(raw_data.assign(extra=1))

    with pytest.raises(ValueError, match="exactement les six features brutes"):
        validate_raw_schema(raw_data.drop(columns="type"))
