from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = PROJECT_ROOT / "demo"


def load_demo_assets(
    model_path: Path = DEMO_DIR / "model.joblib",
    defaults_path: Path = DEMO_DIR / "defaults.json",
) -> tuple[Pipeline, dict[str, Any]]:
    """Load the trusted model artifact and the non-sensitive input profile."""
    model = joblib.load(model_path)
    defaults = json.loads(defaults_path.read_text(encoding="utf-8"))
    return model, defaults


def build_demo_frame(defaults: dict[str, Any], updates: dict[str, Any]) -> pd.DataFrame:
    """Create one prediction row while preserving training-time column order."""
    row = dict(defaults["row"])
    unknown = set(updates) - set(row)
    if unknown:
        raise ValueError(f"Unknown Ames fields: {', '.join(sorted(unknown))}")
    row.update(updates)
    return pd.DataFrame([[row[column] for column in defaults["columns"]]], columns=defaults["columns"])


def predict_price(model: Pipeline, defaults: dict[str, Any], updates: dict[str, Any]) -> float:
    frame = build_demo_frame(defaults, updates)
    return float(model.predict(frame)[0])
