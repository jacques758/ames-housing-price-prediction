from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from ames_housing.demo import load_demo_assets, predict_price


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(page_title="Ames Housing Price Lab", page_icon="🏠", layout="wide")


@st.cache_resource
def assets():
    return load_demo_assets()


@st.cache_data
def measured_results() -> tuple[dict, pd.DataFrame]:
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(ARTIFACTS / "model_comparison.csv")
    return metrics, comparison


model, defaults = assets()
metrics, comparison = measured_results()

st.title("Ames Housing Price Lab")
st.caption(
    "Explore a reproducible Gradient Boosting model trained on 1,460 Ames homes. "
    "No account or personal information is required."
)

validation = metrics["validation"]
metric_columns = st.columns(4)
metric_columns[0].metric("Best model", metrics["best_model"])
metric_columns[1].metric("Validation RMSE", f"${validation['rmse']:,.0f}")
metric_columns[2].metric("Validation MAE", f"${validation['mae']:,.0f}")
metric_columns[3].metric("Validation R²", f"{validation['r2']:.3f}")

st.divider()
st.subheader("Try a price estimate")
st.write("Adjust a few influential property characteristics. Other model inputs use Ames median or most-common values.")

ui = defaults["ui"]
left, middle, right = st.columns(3)
with left:
    overall_quality = st.slider("Overall quality", 1, 10, int(ui["OverallQual"]["default"]))
    living_area = st.number_input(
        "Above-ground living area (sq ft)",
        min_value=int(ui["GrLivArea"]["min"]),
        max_value=int(ui["GrLivArea"]["max"]),
        value=int(ui["GrLivArea"]["default"]),
        step=50,
    )
    basement_area = st.number_input(
        "Basement area (sq ft)",
        min_value=int(ui["TotalBsmtSF"]["min"]),
        max_value=int(ui["TotalBsmtSF"]["max"]),
        value=int(ui["TotalBsmtSF"]["default"]),
        step=50,
    )
with middle:
    year_built = st.slider(
        "Year built",
        int(ui["YearBuilt"]["min"]),
        int(ui["YearBuilt"]["max"]),
        int(ui["YearBuilt"]["default"]),
    )
    garage_cars = st.slider("Garage capacity", 0, 4, int(ui["GarageCars"]["default"]))
    full_baths = st.slider("Full bathrooms", 0, 4, int(ui["FullBath"]["default"]))
with right:
    bedrooms = st.slider("Bedrooms", 0, 8, int(ui["BedroomAbvGr"]["default"]))
    neighborhood = st.selectbox(
        "Neighborhood",
        ui["Neighborhood"]["choices"],
        index=ui["Neighborhood"]["choices"].index(ui["Neighborhood"]["default"]),
    )
    house_style = st.selectbox(
        "House style",
        ui["HouseStyle"]["choices"],
        index=ui["HouseStyle"]["choices"].index(ui["HouseStyle"]["default"]),
    )

updates = {
    "OverallQual": overall_quality,
    "GrLivArea": living_area,
    "TotalBsmtSF": basement_area,
    "YearBuilt": year_built,
    "GarageCars": garage_cars,
    "FullBath": full_baths,
    "BedroomAbvGr": bedrooms,
    "Neighborhood": neighborhood,
    "HouseStyle": house_style,
}

if st.button("Estimate sale price", type="primary", width="stretch"):
    estimate = predict_price(model, defaults, updates)
    st.success(f"Estimated sale price: **${estimate:,.0f}**")
    st.caption("Educational estimate only—not an appraisal, offer, or financial recommendation.")

st.divider()
chart_tab, importance_tab, comparison_tab = st.tabs(
    ["Predictions & residuals", "Feature importance", "Model comparison"]
)
with chart_tab:
    st.image(ARTIFACTS / "prediction_residuals.png", width="stretch")
with importance_tab:
    st.image(ARTIFACTS / "feature_importance.png", width="stretch")
with comparison_tab:
    display = comparison.copy()
    display["rmse"] = display["rmse"].map(lambda value: f"${value:,.0f}")
    display["mae"] = display["mae"].map(lambda value: f"${value:,.0f}")
    display["r2"] = display["r2"].map(lambda value: f"{value:.3f}")
    st.dataframe(display, hide_index=True, width="stretch")

st.info(
    "The demo uses the same leakage-safe preprocessing and fitted Gradient Boosting pipeline "
    "reported in the repository. Uploaded or visitor data is not collected."
)
