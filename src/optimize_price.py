from __future__ import annotations

import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DEMAND_CURVE_PATH, FEATURES_PATH, MODEL_PATH, OPTIMIZATION_FIGURE_PATH, OPTIMIZATION_PATH
from src.data_prep import load_raw_data
from src.features import build_features


def _align_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    return df[feature_cols]


def optimize_product_price(product_id: str = "SKU001") -> pd.DataFrame:
    raw = load_raw_data()
    product_df = raw[raw["product_id"] == product_id].tail(45).copy()

    with open(FEATURES_PATH, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)
    model = joblib.load(MODEL_PATH)

    ref_price = float(product_df["price"].median())
    price_grid = np.linspace(ref_price * 0.8, ref_price * 1.2, 25)
    rows = []

    for price in price_grid:
        scenario = product_df.copy()
        scenario["price"] = price
        scenario["discount_pct"] = ((scenario["base_price"] - scenario["price"]) / scenario["base_price"]).clip(lower=0)
        modeling_df, _ = build_features(scenario)
        X = _align_features(modeling_df.copy(), feature_cols)
        pred_qty = model.predict(X)
        revenue = pred_qty * modeling_df["price"].values
        margin = pred_qty * (modeling_df["price"].values - modeling_df["cost"].values)
        rows.append({
            "product_id": product_id,
            "candidate_price": round(float(price), 2),
            "avg_predicted_quantity": round(float(np.mean(pred_qty)), 2),
            "avg_predicted_revenue": round(float(np.mean(revenue)), 2),
            "avg_predicted_margin": round(float(np.mean(margin)), 2),
        })

    results = pd.DataFrame(rows)
    best_revenue = results.loc[results["avg_predicted_revenue"].idxmax()].to_dict()
    best_margin = results.loc[results["avg_predicted_margin"].idxmax()].to_dict()
    results["revenue_optimal_price"] = best_revenue["candidate_price"]
    results["margin_optimal_price"] = best_margin["candidate_price"]
    results.to_csv(OPTIMIZATION_PATH, index=False)

    plt.figure(figsize=(10, 6))
    plt.plot(results["candidate_price"], results["avg_predicted_revenue"], label="Revenue")
    plt.plot(results["candidate_price"], results["avg_predicted_margin"], label="Margin")
    plt.axvline(best_revenue["candidate_price"], linestyle="--", label="Revenue Optimal")
    plt.axvline(best_margin["candidate_price"], linestyle=":", label="Margin Optimal")
    plt.xlabel("Candidate Price")
    plt.ylabel("Average Predicted Value")
    plt.title(f"Price Optimization Curve - {product_id}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OPTIMIZATION_FIGURE_PATH, dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(results["candidate_price"], results["avg_predicted_quantity"])
    plt.xlabel("Candidate Price")
    plt.ylabel("Average Predicted Quantity")
    plt.title(f"Demand Curve - {product_id}")
    plt.tight_layout()
    plt.savefig(DEMAND_CURVE_PATH, dpi=150)
    plt.close()

    return results
