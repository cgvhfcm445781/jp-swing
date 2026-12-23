import yfinance as yf, pandas as pd, logging
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
G = {"spx":"^GSPC","ndx":"^IXIC","dji":"^DJI","sox":"^SOX","rut":"^RUT","vix":"^VIX","usdjpy":"JPY=X","eurjpy":"EURJPY=X","dxy":"DX-Y.NYB",
     "us10y":"^TNX","nifty":"^NSEI","sensex":"^BSESN","hsi":"^HSI","shc":"000001.SS","kospi":"^KS11","twii":"^TWII","dax":"^GDAXI","ftse":"^FTSE",
     "gold":"GC=F","oil":"CL=F","copper":"HG=F","nkd":"NKD=F","niy":"NIY=F","ewj":"EWJ","dxj":"DXJ","btc":"BTC-USD",
     "xlk":"XLK","xlf":"XLF","xle":"XLE","xli":"XLI","xlv":"XLV","xly":"XLY","xlp":"XLP","xlu":"XLU","xlb":"XLB","smh":"SMH","kre":"KRE","inda":"INDA"}
def fetch(start="2005-01-01", period=None):
    d = yf.download(list(G.values()), start=None if period else start, period=period, progress=False, auto_adjust=True, group_by="ticker")
    out = {}
    for k, t in G.items():
        try: out[k] = d[t][["Open","Close"]].rename(columns={"Open":f"{k}_o","Close":f"{k}_c"})
        except Exception: pass
    g = pd.concat(out.values(), axis=1)
    if period: g = fill_gaps(g)
    return g
def fill_gaps(g):
    """Yahooの日足は日付ごと欠けることがある（例: 2026-12-22のS&P500）→ 1時間足の各日最終値で補う（ライブ用）"""
    try:
        h = yf.download(list(G.values()), period="1mo", interval="1h", progress=False, auto_adjust=True, group_by="ticker")
    except Exception: return g
    g = g.copy(); g.index = pd.to_datetime(g.index).tz_localize(None).normalize()
    for k, t in G.items():
        try: c = h[t]["Close"].dropna()
        except Exception: continue
        if c.empty or f"{k}_c" not in g: continue
        loc = c.index.tz_convert(c.index.tz) if c.index.tz is not None else c.index
        day = pd.Series(c.values, index=loc).groupby(loc.date).last()
        last_t = loc[-1]; h24 = ("=" in t) or t.startswith("BTC")
        for d, v in day.items():
            d = pd.Timestamp(d)
            done = d < pd.Timestamp(last_t.date()) or (not h24 and last_t.hour >= 15)
            if not done: continue
            if d not in g.index: g.loc[d] = float("nan")
            if pd.isna(g.at[d, f"{k}_c"]): g.at[d, f"{k}_c"] = v
    return g.sort_index()
if __name__ == "__main__":
    g = fetch(); g.to_parquet("data/global.parquet")
    print(g.shape); print(g.notna().sum().sort_values().head(12))
