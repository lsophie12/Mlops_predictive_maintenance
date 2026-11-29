import pandas as pd

from mlops_predictive_maintenance.artifacts import (
    dataset_sha256,
    load_model,
    save_metadata,
    save_model,
)


def test_model_and_metadata_can_be_reloaded(tmp_path):
    model = {"name": "random_forest", "threshold": 0.465}
    model_path = tmp_path / "models" / "champion_model.pkl"
    metadata_path = tmp_path / "reports" / "training_metadata.json"

    save_model(model, model_path)
    save_metadata(model, metadata_path)

    assert load_model(model_path) == model
    assert metadata_path.read_text(encoding="utf-8").find('"threshold": 0.465') >= 0


def test_dataset_sha256_is_reproducible(tmp_path):
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame({"value": [1, 2, 3]}).to_csv(dataset_path, index=False)

    assert dataset_sha256(dataset_path) == dataset_sha256(dataset_path)
