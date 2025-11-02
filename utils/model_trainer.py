"""
Implements several prediction models and evaluation metrics.
"""

from dataclasses import dataclass
from typing import Dict
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

@dataclass
class ModelResult:
    name: str
    y_true: np.ndarray
    y_pred: np.ndarray
    rmse: float
    mae: float
    mape: float

def _evaluate(y_true, y_pred) -> tuple:
    """Computes error metrics."""
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-8))) * 100
    return rmse, mae, mape

def train_models(train, test, target_col: str) -> Dict[str, ModelResult]:
    """Trains multiple models and returns their predictions."""
    features = [c for c in train.columns if c not in {"date", "name", target_col}]
    X_train, y_train = train[features], train[target_col]
    X_test, y_test = test[features], test[target_col]

    models = {
        "LinearRegression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=0),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=200, random_state=0)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse, mae, mape = _evaluate(y_test, preds)
        results[name] = ModelResult(name, y_test.values, preds, rmse, mae, mape)

    # Naive baseline
    naive_pred = np.full_like(y_test, fill_value=y_train.iloc[-1])
    rmse, mae, mape = _evaluate(y_test, naive_pred)
    results["NaiveLast"] = ModelResult("NaiveLast", y_test.values, naive_pred, rmse, mae, mape)

    return results
