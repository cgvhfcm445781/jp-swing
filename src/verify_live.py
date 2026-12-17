# live.py の判定ロジックが バックテストと一致するかを過去データで照合
import sys; sys.path.insert(0, "src")
import pandas as pd, live
pr = pd.read_parquet("data/prices.parquet"); pr.columns = [c.lower() for c in pr.columns]
pr = pr[pr.date >= "2023-01-01"]
frames = {t: g.set_index("date").rename(columns=str.capitalize)[["Open","High","Low","Close","Volume"]] for t, g in pr.groupby("ticker")}
n225 = pd.read_parquet("data/index.parquet").n225
p, q, day = live.compute(frames, n225)
sig = []
for d in day.index[day.signal_day.fillna(False)]:
    sig += [(d, t) for t in live.candidates(q, day, d).ticker]
from common import dedupe
L = pd.DataFrame(sig, columns=["date", "ticker"]); L["d_ma25"] = 0; L = dedupe(L)
B = pd.read_csv("results/trades.csv", parse_dates=["date"]); B = B[B.date >= "2024-01-01"]
L = L[L.date >= "2024-01-01"]
m = B.merge(L, on=["date","ticker"], how="outer", indicator=True)
print(m._merge.value_counts()); print(m[m._merge != "both"])
