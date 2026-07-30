from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42


@dataclass(frozen=True)
class ModelResult:
    model: str
    rmse: float
    mae: float
    r2: float


def split_data(
    features: pd.DataFrame, target: pd.Series, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=RANDOM_STATE,
    )


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, make_column_selector(dtype_include="number")),
            ("categorical", categorical, make_column_selector(dtype_exclude="number")),
        ]
    )


def build_models() -> dict[str, Pipeline]:
    estimators = {
        "Baseline (median)": DummyRegressor(strategy="median"),
        "Ridge": Ridge(alpha=20.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.04,
            max_depth=2,
            loss="huber",
            random_state=RANDOM_STATE,
        ),
    }
    return {
        name: Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])
        for name, estimator in estimators.items()
    }


def compare_models(
    features: pd.DataFrame,
    target: pd.Series,
    models: dict[str, Pipeline] | None = None,
    folds: int = 5,
) -> pd.DataFrame:
    models = models or build_models()
    splitter = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }
    results: list[ModelResult] = []
    for name, pipeline in models.items():
        scores = cross_validate(
            pipeline,
            features,
            target,
            cv=splitter,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        results.append(
            ModelResult(
                model=name,
                rmse=float(-scores["test_rmse"].mean()),
                mae=float(-scores["test_mae"].mean()),
                r2=float(scores["test_r2"].mean()),
            )
        )
    return pd.DataFrame([result.__dict__ for result in results]).sort_values("rmse")

