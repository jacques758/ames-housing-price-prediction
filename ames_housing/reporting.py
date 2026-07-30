from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline


def validation_metrics(target: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(target, predictions)),
        "mae": float(mean_absolute_error(target, predictions)),
        "r2": float(r2_score(target, predictions)),
    }


def save_diagnostics(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    output: Path,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    predictions = model.predict(features)
    residuals = target.to_numpy() - predictions

    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.scatterplot(x=predictions, y=target, alpha=0.65, ax=axes[0])
    low, high = float(min(predictions.min(), target.min())), float(
        max(predictions.max(), target.max())
    )
    axes[0].plot([low, high], [low, high], "--", color="#cc4b37")
    axes[0].set(xlabel="Predicted price", ylabel="Actual price", title="Predicted vs. actual")
    sns.scatterplot(x=predictions, y=residuals, alpha=0.65, ax=axes[1])
    axes[1].axhline(0, linestyle="--", color="#cc4b37")
    axes[1].set(xlabel="Predicted price", ylabel="Residual", title="Residuals")
    figure.tight_layout()
    figure.savefig(output / "prediction_residuals.png", dpi=180)
    plt.close(figure)

    importance = permutation_importance(
        model,
        features,
        target,
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    frame = pd.DataFrame(
        {"feature": features.columns, "importance": importance.importances_mean}
    ).nlargest(15, "importance")
    figure, axis = plt.subplots(figsize=(9, 6))
    sns.barplot(data=frame, x="importance", y="feature", color="#246b9e", ax=axis)
    axis.set_title("Permutation feature importance")
    figure.tight_layout()
    figure.savefig(output / "feature_importance.png", dpi=180)
    plt.close(figure)

