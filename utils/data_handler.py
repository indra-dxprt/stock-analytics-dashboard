"""
Handles loading, filtering, and summarizing stock data.
"""

import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/historical_stocks.csv")

def load_data() -> pd.DataFrame:
    """Reads the merged dataset and performs light cleaning."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"File not found at {DATA_PATH.resolve()}")
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["name", "date"])
    return df

def available_stocks(df: pd.DataFrame) -> list:
    """Returns a sorted list of all available stock tickers."""
    return sorted(df["name"].unique().tolist())

def get_stock(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Extracts one stock's data for analysis."""
    sub = df[df["name"] == ticker].copy()
    sub = sub.sort_values("date")
    return sub.reset_index(drop=True)

def basic_summary(sub: pd.DataFrame) -> dict:
    """Computes a quick overview of the stock."""
    return {
        "Start Date": sub["date"].min().strftime("%Y-%m-%d"),
        "End Date": sub["date"].max().strftime("%Y-%m-%d"),
        "Total Days": len(sub),
        "Average Close": round(sub["close"].mean(), 2),
        "Max Close": round(sub["close"].max(), 2),
        "Min Close": round(sub["close"].min(), 2),
    }
