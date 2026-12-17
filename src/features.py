import numpy as np, pandas as pd
def rsi(s, n):
    d = s.diff(); up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100/(1+up/dn.replace(0, np.nan))
def per_stock(g, H=10):
    g = g.sort_values("date").copy()
    c, o, h, l, v = g.close, g.open, g.high, g.low, g.volume
    for n in (5, 25, 75, 200): g[f"d_ma{n}"] = c/c.rolling(n).mean()-1
    g["ma200_slope"] = c.rolling(200).mean().pct_change(20)
    for n in (1, 3, 5, 10, 20, 60): g[f"r{n}"] = c.pct_change(n)
    g["rsi2"], g["rsi3"], g["rsi14"] = rsi(c, 2), rsi(c, 3), rsi(c, 14)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    g["atr"] = tr.rolling(14).mean()/c
    g["vol20"] = c.pct_change().rolling(20).std()
    g["vratio"] = v/v.rolling(20).mean()
    g["turnover"] = (c*v).rolling(20).mean()
    g["dd52"] = c/c.rolling(250).max()-1
    g["bb"] = (c-c.rolling(20).mean())/c.rolling(20).std()
    g["clv"] = (c-l)/(h-l).replace(0, np.nan)
    dn = (c.diff() < 0).astype(int); g["down_streak"] = dn.groupby((dn == 0).cumsum()).cumsum()
    g["gap"] = o/c.shift()-1
    # entry next open, exit close at day H (H trading days holding)
    eo = o.shift(-1)
    g["entry"] = eo
    g[f"fwd{H}"] = c.shift(-H)/eo-1
    # path max/min (for TP/SL simulation) stored as arrays later
    g["fhi"] = pd.concat([h.shift(-k)/eo-1 for k in range(1, H+1)], axis=1).max(axis=1)
    g["flo"] = pd.concat([l.shift(-k)/eo-1 for k in range(1, H+1)], axis=1).min(axis=1)
    return g
def build(prices, idx, H=10):
    p = pd.concat([per_stock(g, H).assign(ticker=t) for t, g in prices.groupby("ticker")], ignore_index=True)
    p = p[p.close > 0]
    # market features
    m = idx.copy(); m.index.name = "date"
    for k in ("n225", "topix_etf"):
        s = m[k].ffill()
        m[f"{k}_r5"] = s.pct_change(5); m[f"{k}_r20"] = s.pct_change(20)
        m[f"{k}_d200"] = s/s.rolling(200).mean()-1; m[f"{k}_d25"] = s/s.rolling(25).mean()-1
        m[f"{k}_rsi2"] = rsi(s, 2)
    m = m.drop(columns=["n225", "topix_etf"]).reset_index()
    p = p.merge(m, on="date", how="left")
    # cross-sectional breadth
    g = p.groupby("date")
    p["breadth25"] = g.d_ma25.transform(lambda x: (x > 0).mean())
    up = g.r1.apply(lambda x: (x > 0).sum()); dn = g.r1.apply(lambda x: (x < 0).sum())
    ar = (up.rolling(25).sum()/dn.rolling(25).sum()).rename("adv_ratio25")  # 騰落レシオ(25日)
    p = p.merge(ar.reset_index(), on="date", how="left"); g = p.groupby("date")
    p["xs_r5_rank"] = g.r5.rank(pct=True)
    p["xs_r20_rank"] = g.r20.rank(pct=True)
    p["rel5"] = p.r5 - p.topix_etf_r5
    p["mkt_fwd10"] = g.fwd10.transform("mean")
    return p
if __name__ == "__main__":
    pr = pd.read_parquet("data/prices.parquet"); ix = pd.read_parquet("data/index.parquet")
    p = build(pr, ix); p.to_parquet("data/panel.parquet"); print(p.shape)
    print(p.fwd10.describe())
