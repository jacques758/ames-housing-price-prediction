from __future__ import annotations

import pandas as pd
from sklearn.datasets import fetch_openml


def fetch_ames() -> tuple[pd.DataFrame, pd.Series]:
    """Fetch OpenML data set 42165 without adding it to Git history."""
    bunch = fetch_openml(data_id=42165, as_frame=True, parser="auto")
    features = bunch.data.copy()
    target = pd.to_numeric(bunch.target, errors="raise").rename("SalePrice")
    return features, target

