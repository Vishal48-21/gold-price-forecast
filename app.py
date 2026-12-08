import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Gold 5-Day Forecast", layout="wide")

@st.cache_resource
def load_artifact():
    return joblib.load("gold_5d_model.joblib")

@st.cache_data(ttl=3600)
def fetch_live_features():
    tickers = ["GC=F", "DX-Y.NYB", "^TNX", "TIP", "^VIX", "USDINR=X"]
    raw = yf.download(tickers, period="6mo", auto_adjust=True)["Close"].ffill().dropna()

    df = pd.DataFrame(index=raw.index)
    df["Close"] = raw["GC=F"]
    df["USD_INR"] = raw["USDINR=X"]
    df["Gold_Ret_5d"] = raw["GC=F"].pct_change(5)
    df["Gold_Vol_10d"] = raw["GC=F"].pct_change(1).rolling(10).std()
    df["BB_ZScore"] = (raw["GC=F"] - raw["GC=F"].rolling(20).mean()) / (raw["GC=F"].rolling(20).std() + 1e-9)
    df["DXY_Ret_5d"] = raw["DX-Y.NYB"].pct_change(5)
    df["TNX_Diff_5d"] = raw["^TNX"].diff(5)
    df["TIP_Ret_5d"] = raw["TIP"].pct_change(5)
    df["VIX_Level"] = raw["^VIX"]

    return df.dropna()

artifact = load_artifact()
model = artifact["model"]
features = artifact["features"]

st.title("Gold 5-Day Directional Forecast (GC=F)")

with st.spinner("Fetching latest market data..."):
    df = fetch_live_features()

latest = df.iloc[[-1]]
prob_up = float(model.predict_proba(latest[features])[0, 1])
last_date = latest.index[0].date()
last_usd = float(latest["Close"].values[0])
last_inr_10g = (last_usd * float(latest["USD_INR"].values[0]) / 31.1035) * 10

if prob_up >= 0.60:
    signal = "BULLISH (HIGH CONFIDENCE)"
elif prob_up <= 0.40:
    signal = "BEARISH (HIGH CONFIDENCE)"
else:
    signal = "NEUTRAL (NO STATISTICAL EDGE)"

col1, col2, col3, col4 = st.columns(4)
col1.metric("Last Market Close", str(last_date))
col2.metric("Gold Spot (USD/oz)", f"${last_usd:,.2f}")
col3.metric("Gold Spot (INR/10g)", f"₹{last_inr_10g:,.0f}")
col4.metric("5-Day Up Probability", f"{prob_up * 100:.1f}%", signal)

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df.index[-90:],
    y=df["Close"].iloc[-90:],
    mode="lines",
    name="Gold Close (USD)",
    line=dict(color="#FFD700", width=2.5)
))
fig.update_layout(
    title="COMEX Gold Futures (Last 90 Trading Days)",
    yaxis_title="Price (USD/oz)",
    template="plotly_dark",
    height=420
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("View Latest Macro & Technical Feature Values"):
    st.dataframe(latest[features].round(4), use_container_width=True)
