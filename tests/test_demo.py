from math import isfinite

from ames_housing.demo import build_demo_frame, load_demo_assets, predict_price


def test_demo_assets_produce_a_finite_prediction() -> None:
    model, defaults = load_demo_assets()
    prediction = predict_price(model, defaults, {"OverallQual": 7, "GrLivArea": 1800})
    assert isfinite(prediction)
    assert 20_000 < prediction < 1_000_000


def test_demo_frame_preserves_training_columns() -> None:
    _, defaults = load_demo_assets()
    frame = build_demo_frame(defaults, {"Neighborhood": "NAmes"})
    assert list(frame.columns) == defaults["columns"]
    assert frame.loc[0, "Neighborhood"] == "NAmes"
