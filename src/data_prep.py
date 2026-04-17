import pandas as pd
from src.config import RAW_DATA_PATH


def load_raw_data() -> pd.DataFrame:
    df = pd.read_csv(RAW_DATA_PATH, parse_dates=["date"])
    return df.sort_values(["product_id", "date"]).reset_index(drop=True)
