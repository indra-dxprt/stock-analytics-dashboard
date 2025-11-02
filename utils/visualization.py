"""
Visual components for charts and comparisons.
"""

import plotly.graph_objects as go
import pandas as pd

def line_chart(df: pd.DataFrame):
    """Shows the stock's historical closing price."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["close"], mode="lines", name="Close"))
    fig.update_layout(title="Closing Price History", xaxis_title="Date", yaxis_title="Price")
    return fig

def compare_predictions(dates, actual, predictions_dict):
    """Compares multiple model predictions with actual values."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=actual, mode="lines", name="Actual", line=dict(color="black")))
    for model_name, y_pred in predictions_dict.items():
        fig.add_trace(go.Scatter(x=dates, y=y_pred, mode="lines", name=model_name))
    fig.update_layout(title="Actual vs Predicted", xaxis_title="Date", yaxis_title="Price")
    return fig
