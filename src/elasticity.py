from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.config import ELASTICITY_PATH
from src.data_prep import load_raw_data


def calculate_elasticity() -> pd.DataFrame:
    df = load_raw_data().copy()
    df = df[(df["price"] > 0) & (df["quantity"] > 0)].copy()
    df["log_price"] = np.log(df["price"])
    df["log_quantity"] = np.log(df["quantity"])
    df["log_competitor_price"] = np.log(df["competitor_price"])

    rows = []
    for product_id, grp in df.groupby("product_id"):
        if len(grp) < 20:
            continue
        X = grp[["log_price", "log_competitor_price", "promo_flag"]]
        y = grp["log_quantity"]
        model = LinearRegression()
        model.fit(X, y)
        rows.append(
            {
                "product_id": product_id,
                "own_price_elasticity": round(float(model.coef_[0]), 4),
                "cross_price_elasticity": round(float(model.coef_[1]), 4),
                "promo_effect": round(float(model.coef_[2]), 4),
                "observations": int(len(grp)),
            }
        )

    result = pd.DataFrame(rows).sort_values("product_id")
    result.to_csv(ELASTICITY_PATH, index=False)
    return result
