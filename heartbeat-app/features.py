"""Feature engineering shared by train.py and app.py (same steps as our Week 2/3 notebook)."""
import numpy as np
import pandas as pd

RAW_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
CAT_COLS = ["cp", "restecg", "slope", "thal"]
CATEGORIES = [[1, 2, 3, 4], [0, 1, 2], [1, 2, 3], [3, 6, 7]]
NUM_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak", "hr_reserve_ratio"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hr_reserve_ratio"] = df["thalach"] / (220 - df["age"])
    df["oldpeak"] = np.log1p(df["oldpeak"])
    return df
