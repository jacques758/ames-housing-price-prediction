from pathlib import Path

import numpy as np
import pandas as pd

from ames_housing.modeling import build_models, compare_models, split_data
from ames_housing.reporting import validation_metrics


def fixture() -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(Path(__file__).parent / "fixtures" / "ames_tiny.csv")
    return frame.drop(columns="SalePrice"), frame["SalePrice"]


def test_split_is_deterministic() -> None:
    features, target = fixture()
    first = split_data(features, target)
    second = split_data(features, target)
    assert first[0].index.tolist() == second[0].index.tolist()
    assert first[1].index.tolist() == second[1].index.tolist()


def test_pipeline_handles_missing_and_unseen_categories() -> None:
    features, target = fixture()
    features.loc[0, "LotArea"] = np.nan
    train = features.iloc[:-1]
    test = features.iloc[[-1]].copy()
    test.loc[:, "Neighborhood"] = "NeverSeen"
    model = build_models()["Ridge"].fit(train, target.iloc[:-1])
    assert np.isfinite(model.predict(test)).all()


def test_metrics_are_finite() -> None:
    metrics = validation_metrics(pd.Series([100.0, 200.0]), np.array([110.0, 190.0]))
    assert all(np.isfinite(value) for value in metrics.values())


def test_reproducible_model_ranking_and_leakage_safe_pipeline() -> None:
    features, target = fixture()
    models = {name: model for name, model in build_models().items() if name != "Random Forest"}
    first = compare_models(features, target, models=models, folds=3)
    second = compare_models(features, target, models=models, folds=3)
    assert first["model"].tolist() == second["model"].tolist()
    assert np.allclose(first["rmse"], second["rmse"])
    assert all("preprocess" in model.named_steps for model in models.values())

