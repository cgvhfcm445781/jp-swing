import pandas as pd, numpy as np
COST = 0.002  # 往復コスト+スリッページ 0.2%
def load():
    p = pd.read_parquet("data/panel.parquet")
    p = p[(p.fwd10.abs() < 0.8) & (p.r1.abs() < 0.5) & (p.turnover > 3e8)].dropna(subset=["fwd10", "d_ma200"])
    p["ret"] = p.fwd10 - COST
    return p
def dedupe(sig, H=10):
    """同一銘柄は保有中(H日)の再エントリー禁止"""
    sig = sig.sort_values(["ticker", "date"]); keep = []
    dates = sorted(sig.date.unique()); di = {d: i for i, d in enumerate(dates)}
    allds = pd.Index(sorted(sig.date.unique()))
    last = {}
    for t, d in zip(sig.ticker.values, sig.date.values):
        keep.append(not (t in last and (d - last[t]).astype("timedelta64[D]").astype(int) < H*1.45))
        if keep[-1]: last[t] = d
    return sig[np.array(keep)]
def stats(s, col="ret"):
    if len(s) == 0: return dict(n=0)
    return dict(n=len(s), days=s.date.nunique(), win=(s[col] > 0).mean(), mean=s[col].mean(), med=s[col].median())
