"""
Interactive Streamlit application for stock trend analysis and prediction.
"""

import streamlit as st
import pandas as pd

from utils.data_handler import load_data, available_stocks, get_stock, basic_summary
from utils.feature_engineering import add_indicators, prepare_supervised, train_test_split
from utils.model_trainer import train_models
from utils.visualization import line_chart, compare_predictions

st.set_page_config(page_title="Stock Analytics Dashboard", layout="wide")

st.title("Stock Analytics Dashboard")
st.write("Explore historical performance and run simple ML forecasts on local stock data.")

with st.sidebar:
    st.header("Configuration")
    forecast_horizon = st.number_input("Forecast horizon (days ahead)", 1, 10, 1)
    test_ratio = st.slider("Test split ratio (%)", 10, 40, 20)
    show_features = st.checkbox("Preview feature data", value=False)

try:
    df = load_data()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

tickers = available_stocks(df)
selected = st.selectbox("Choose a stock symbol", tickers, index=0)

stock_df = get_stock(df, selected)
summary = basic_summary(stock_df)

col1, col2 = st.columns(2)
with col1:
    st.write("### Summary")
    st.table(pd.DataFrame(summary, index=["Value"]).T)
with col2:
    st.plotly_chart(line_chart(stock_df), use_container_width=True)

st.write("### Feature Engineering")
features_df = add_indicators(stock_df)
supervised_df = prepare_supervised(features_df, forecast_horizon)

if show_features:
    st.dataframe(supervised_df.head(15))

train_df, test_df = train_test_split(supervised_df, test_ratio / 100)

st.write("### Model Training")
with st.spinner("Running models..."):
    results = train_models(train_df, test_df, f"target_t+{forecast_horizon}")

metrics = [
    {"Model": name, "RMSE": round(res.rmse, 3), "MAE": round(res.mae, 3), "MAPE %": round(res.mape, 2)}
    for name, res in results.items()
]
st.dataframe(pd.DataFrame(metrics).sort_values("RMSE"))

preds = {name: res.y_pred for name, res in results.items()}
test_dates = test_df["date"]
actuals = list(results.values())[0].y_true

st.plotly_chart(compare_predictions(test_dates, actuals, preds), use_container_width=True)

st.markdown("---")
st.caption("Local analysis only. No external API calls or data fetching.")
