from __future__ import annotations

import pandas as pd


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    data = df.copy().sort_values(["product_id", "date"]).reset_index(drop=True)

    data["day_of_week"] = data["date"].dt.dayofweek
    data["month"] = data["date"].dt.month
    data["week_of_year"] = data["date"].dt.isocalendar().week.astype(int)
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
    data["price_diff"] = data["price"] - data["competitor_price"]
    data["relative_price_index"] = data["price"] / data["competitor_price"]
    data["promo_intensity"] = data["discount_pct"]

    data["lag_quantity_1"] = data.groupby("product_id")["quantity"].shift(1)
    data["lag_quantity_7"] = data.groupby("product_id")["quantity"].shift(7)
    data["rolling_quantity_7"] = (
        data.groupby("product_id")["quantity"]
        .shift(1)
        .rolling(7)
        .mean()
        .reset_index(level=0, drop=True)
    )
    data["rolling_price_7"] = (
        data.groupby("product_id")["price"]
        .shift(1)
        .rolling(7)
        .mean()
        .reset_index(level=0, drop=True)
    )

    data["unit_margin"] = data["price"] - data["cost"]
    data["stock_cover_ratio"] = data["stock"] / data["quantity"].clip(lower=1)

    categorical_cols = ["product_id", "category", "region", "store_format"]
    model_data = pd.get_dummies(data, columns=categorical_cols, drop_first=False)
    model_data = model_data.dropna().reset_index(drop=True)

    excluded = {"date", "quantity", "revenue", "margin"}
    feature_cols = [c for c in model_data.columns if c not in excluded]
    return model_data, feature_cols
