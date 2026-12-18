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
    return pd.concat(out.values(), axis=1)
if __name__ == "__main__":
    g = fetch(); g.to_parquet("data/global.parquet")
    print(g.shape); print(g.notna().sum().sort_values().head(12))
