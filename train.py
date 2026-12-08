import joblib
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

tickers = ["GC=F", "DX-Y.NYB", "^TNX", "TIP", "^VIX", "USDINR=X"]
raw = yf.download(tickers, start="2010-01-01", auto_adjust=True)["Close"].ffill().dropna()

df = pd.DataFrame(index=raw.index)
df["Gold_Ret_5d"] = raw["GC=F"].pct_change(5)
df["Gold_Vol_10d"] = raw["GC=F"].pct_change(1).rolling(10).std()
df["BB_ZScore"] = (raw["GC=F"] - raw["GC=F"].rolling(20).mean()) / (raw["GC=F"].rolling(20).std() + 1e-9)
df["DXY_Ret_5d"] = raw["DX-Y.NYB"].pct_change(5)
df["TNX_Diff_5d"] = raw["^TNX"].diff(5)
df["TIP_Ret_5d"] = raw["TIP"].pct_change(5)
df["VIX_Level"] = raw["^VIX"]

HORIZON = 5
df["Target_Dir"] = (raw["GC=F"].pct_change(HORIZON).shift(-HORIZON) > 0).astype(int)
clean_df = df.dropna().copy()

features = ["Gold_Ret_5d", "Gold_Vol_10d", "BB_ZScore", "DXY_Ret_5d", "TNX_Diff_5d", "TIP_Ret_5d", "VIX_Level"]
window_size = 756

clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
clf.fit(clean_df[features].iloc[-window_size:], clean_df["Target_Dir"].iloc[-window_size:])

joblib.dump({"model": clf, "features": features}, "gold_5d_model.joblib")
print("Updated gold_5d_model.joblib successfully.")
