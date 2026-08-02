# Ames Housing Price Prediction

[![CI](https://github.com/jacques758/ames-housing-price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/jacques758/ames-housing-price-prediction/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A reproducible regression case study built with pandas and scikit-learn. It replaces a broad coursework notebook with a focused package, executed narrative, tests, and measured results.

## Live demo

The public Streamlit demo requires no account and no API key. Visitors can adjust influential housing features, generate an estimate with the verified pipeline, and inspect the measured diagnostics.

**Live URL:** [Ames Housing Price Lab](https://ames-housing-price-lab.streamlit.app/)

## Verified result

Gradient Boosting ranked first with a **five-fold training RMSE of $28,640** and mean **R² of 0.861**. On the untouched validation set, it achieved **RMSE $32,819**, **MAE $17,915**, and **R² 0.860**. The run used 1,460 homes and 80 input features with random seed 42.

![Predicted values and residuals](artifacts/prediction_residuals.png)

![Permutation feature importance](artifacts/feature_importance.png)

## What it compares

- Median baseline.
- Regularized linear regression (Ridge).
- Random Forest.
- Gradient Boosting.
- Five-fold RMSE, MAE, and R² on the training partition.
- Final RMSE, MAE, and R² on one untouched 20% validation partition.

## Leakage-safe workflow

```mermaid
flowchart LR
    A[OpenML Ames data] --> B[Deterministic 80/20 split]
    B --> C[5-fold CV on training only]
    C --> D[Fold-local imputation]
    D --> E[Scaling + one-hot encoding]
    E --> F[Four regressors]
    F --> G[Select lowest CV RMSE]
    G --> H[One final validation evaluation]
```

Missing numeric values are median-imputed; categorical values use most-frequent imputation and an unknown-category-safe encoder. The whole preprocessing graph stays inside each model pipeline and each fold.

## Reproduce

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
ames-train
pytest --cov=ames_housing
```

The training command fetches OpenML data set 42165 and writes:

- `artifacts/metrics.json`
- `artifacts/model_comparison.csv`
- `artifacts/prediction_residuals.png`
- `artifacts/feature_importance.png`
- an ignored serialized model for local use

The dataset itself stays out of Git history. `tests/fixtures/ames_tiny.csv` is a small offline test fixture.

## Project structure

```text
app.py           no-login Streamlit prediction and diagnostics demo
demo/            trusted fitted model plus non-sensitive default input profile
ames_housing/    reusable data, modeling, reporting, and training code
notebooks/       executed narrative case study
tests/           deterministic offline tests and fixture
artifacts/       measured tables and plots (model binary ignored)
```

## Tests

Tests cover deterministic splitting, missing values, unseen categories, finite metrics, fold-safe preprocessing, and reproducible model ranking. CI also executes the notebook.

## Limitations

- OpenML access is required for a fresh full-data run.
- Cross-validation estimates vary when the split/model configuration changes.
- Feature importance is predictive association, not causation.
- The model is an educational case study, not a professional property appraisal.
