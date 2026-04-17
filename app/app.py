from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.config import ELASTICITY_PATH, FEATURES_PATH, METRICS_PATH, MODEL_PATH, OPTIMIZATION_PATH, RAW_DATA_PATH
from src.features import build_features

st.set_page_config(page_title="Pricing Decision Engine", layout="wide")

st.title("Retail Pricing Decision Engine")
st.caption("Demand forecasting, elasticity, simulation, and optimization dashboard")

if not MODEL_PATH.exists():
    st.error("Model not found. Run 'python main.py' first.")
    st.stop()

raw = pd.read_csv(RAW_DATA_PATH, parse_dates=["date"])
model = joblib.load(MODEL_PATH)
with open(FEATURES_PATH, "r", encoding="utf-8") as f:
    feature_cols = json.load(f)
with open(METRICS_PATH, "r", encoding="utf-8") as f:
    metrics = json.load(f)
elasticity_df = pd.read_csv(ELASTICITY_PATH) if ELASTICITY_PATH.exists() else pd.DataFrame()
opt_df = pd.read_csv(OPTIMIZATION_PATH) if OPTIMIZATION_PATH.exists() else pd.DataFrame()

col1, col2, col3 = st.columns(3)
col1.metric("RMSE", metrics.get("rmse"))
col2.metric("MAE", metrics.get("mae"))
col3.metric("R²", metrics.get("r2"))

products = sorted(raw["product_id"].unique())
selected_product = st.selectbox("Choose product", products, index=0)
base = raw[raw["product_id"] == selected_product].tail(30).copy()

median_price = float(base["price"].median())
median_comp = float(base["competitor_price"].median())
default_discount = float(base["discount_pct"].median())

left, right = st.columns([1, 2])
with left:
    new_price = st.slider("Set product price", min_value=float(round(median_price * 0.7, 2)), max_value=float(round(median_price * 1.3, 2)), value=float(round(median_price, 2)))
    competitor_price = st.slider("Set competitor price", min_value=float(round(median_comp * 0.7, 2)), max_value=float(round(median_comp * 1.3, 2)), value=float(round(median_comp, 2)))
    promo_flag = st.selectbox("Promotion active?", [0, 1], index=0)
    scenario_name = st.text_input("Scenario name", value="Custom scenario")

scenario = base.copy()
scenario["price"] = new_price
scenario["competitor_price"] = competitor_price
scenario["promo_flag"] = promo_flag
scenario["discount_pct"] = ((scenario["base_price"] - scenario["price"]) / scenario["base_price"]).clip(lower=0.0)

model_df, _ = build_features(scenario)
for col in feature_cols:
    if col not in model_df.columns:
        model_df[col] = 0
X = model_df[feature_cols]
pred_qty = model.predict(X)
model_df["predicted_quantity"] = pred_qty
model_df["predicted_revenue"] = model_df["predicted_quantity"] * model_df["price"]
model_df["predicted_margin"] = model_df["predicted_quantity"] * (model_df["price"] - model_df["cost"])

with right:
    k1, k2, k3 = st.columns(3)
    k1.metric("Avg predicted qty", round(float(model_df["predicted_quantity"].mean()), 2))
    k2.metric("Avg predicted revenue", round(float(model_df["predicted_revenue"].mean()), 2))
    k3.metric("Avg predicted margin", round(float(model_df["predicted_margin"].mean()), 2))
    st.line_chart(model_df[["predicted_quantity", "predicted_revenue", "predicted_margin"]])

st.subheader("Optimization reference")
if not opt_df.empty:
    st.dataframe(opt_df.head(10), use_container_width=True)

st.subheader("Elasticity summary")
if not elasticity_df.empty:
    st.dataframe(elasticity_df, use_container_width=True)

st.subheader("Scenario details")
show_cols = ["price", "competitor_price", "promo_flag", "predicted_quantity", "predicted_revenue", "predicted_margin"]
st.dataframe(model_df[show_cols].head(15), use_container_width=True)

st.success(f"Scenario '{scenario_name}' evaluated successfully.")
