from __future__ import annotations

import json
from pathlib import Path

from src.config import METRICS_PATH


def read_metrics() -> dict:
    if not Path(METRICS_PATH).exists():
        raise FileNotFoundError("Metrics file not found. Run python main.py first.")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
