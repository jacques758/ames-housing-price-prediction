from __future__ import annotations

import json
from pathlib import Path

import joblib

from .data import fetch_ames
from .modeling import build_models, compare_models, split_data
from .reporting import save_diagnostics, validation_metrics


def run(output: Path = Path("artifacts")) -> dict[str, object]:
    features, target = fetch_ames()
    train_features, valid_features, train_target, valid_target = split_data(features, target)
    comparison = compare_models(train_features, train_target)
    best_name = str(comparison.iloc[0]["model"])
    best_model = build_models()[best_name]
    best_model.fit(train_features, train_target)
    predictions = best_model.predict(valid_features)
    metrics = validation_metrics(valid_target, predictions)

    output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output / "model_comparison.csv", index=False)
    save_diagnostics(best_model, valid_features, valid_target, output)
    joblib.dump(best_model, output / "best_model.joblib")
    result: dict[str, object] = {
        "best_model": best_name,
        "validation": metrics,
        "cross_validation": comparison.to_dict(orient="records"),
        "rows": len(features),
        "features": features.shape[1],
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    result = run()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

