"""
Generates technical indicators and transforms time series into model features.
"""

import pandas as pd
import numpy as np

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Adds several moving averages and volatility measures."""
    df = df.copy()
    df["return_1d"] = df["close"].pct_change()
    df["log_return"] = np.log(df["close"]).diff()
    for window in [5, 10, 20, 50]:
        df[f"ma_{window}"] = df["close"].rolling(window).mean()
        df[f"volatility_{window}"] = df["close"].rolling(window).std()
    df["momentum_10"] = df["close"].pct_change(10)
    df["price_range"] = (df["high"] - df["low"]) / df["close"]
    df = df.dropna().reset_index(drop=True)
    return df

def prepare_supervised(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Shifts target variable for supervised learning."""
    out = df.copy()
    out[f"target_t+{horizon}"] = out["close"].shift(-horizon)
    out = out.dropna().reset_index(drop=True)
    return out

def train_test_split(df: pd.DataFrame, test_ratio: float = 0.2):
    """Splits data chronologically into training and test sets."""
    n = len(df)
    split = int(n * (1 - test_ratio))
    return df.iloc[:split].copy(), df.iloc[split:].copy()
