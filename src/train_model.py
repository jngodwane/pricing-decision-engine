from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.config import FEATURE_IMPORTANCE_PATH, FEATURES_PATH, METRICS_PATH, MODEL_PATH, PROCESSED_DATA_PATH
from src.data_prep import load_raw_data
from src.features import build_features


def train_demand_model() -> dict:
    raw = load_raw_data()
    modeling_df, feature_cols = build_features(raw)
    modeling_df.to_csv(PROCESSED_DATA_PATH, index=False)

    X = modeling_df[feature_cols]
    y = modeling_df["quantity"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = GradientBoostingRegressor(random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = {
        "rmse": round(float(mean_squared_error(y_test, preds) ** 0.5), 4),
        "mae": round(float(mean_absolute_error(y_test, preds)), 4),
        "r2": round(float(r2_score(y_test, preds)), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FEATURES_PATH, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    joblib.dump(model, MODEL_PATH)

    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(12)
    plt.figure(figsize=(10, 6))
    importances.sort_values().plot(kind="barh")
    plt.title("Top Feature Importances")
    plt.tight_layout()
    plt.savefig(FEATURE_IMPORTANCE_PATH, dpi=150)
    plt.close()

    return metrics
