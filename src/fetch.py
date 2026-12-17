import sys, time, pandas as pd, yfinance as yf, logging
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
sys.path.insert(0, "src"); from universe import TICKERS
def fetch(tickers, period="max", start=None):
    out = []
    for i in range(0, len(tickers), 40):
        b = tickers[i:i+40]
        d = yf.download(b, period=None if start else period, start=start, progress=False,
                        auto_adjust=True, group_by="ticker", threads=True)
        for t in b:
            try:
                x = d[t].dropna(how="all").copy()
                if len(x) < 300: continue
                x["ticker"] = t; out.append(x.reset_index())
            except Exception: pass
        time.sleep(1)
    return pd.concat(out, ignore_index=True)
if __name__ == "__main__":
    df = fetch(TICKERS, start="2005-01-01")
    df.columns = [c.lower() for c in df.columns]
    df.to_parquet("data/prices.parquet"); print(df.shape, df.ticker.nunique())
    idx = yf.download(["^N225","1306.T"], start="2005-01-01", progress=False, auto_adjust=True, group_by="ticker")
    pd.DataFrame({"n225": idx["^N225"]["Close"], "topix_etf": idx["1306.T"]["Close"]}).to_parquet("data/index.parquet")
