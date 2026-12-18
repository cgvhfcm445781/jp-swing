"""J-Quants全銘柄 → 特徴量パネル（上場廃止銘柄を含む＝生存者バイアスなし）"""
import sys, glob; sys.path.insert(0, "src")
import pandas as pd, numpy as np, requests
from features import per_stock, rsi
from exitvec import add_exit_returns, add_exit_sl
def load_bars():
    b = pd.concat([pd.read_parquet(f, columns=["Date","Code","AdjO","AdjH","AdjL","AdjC","AdjVo","Va"]) for f in sorted(glob.glob("data/jq/bars/*.parquet"))])
    b = b.rename(columns={"Date":"date","Code":"code","AdjO":"open","AdjH":"high","AdjL":"low","AdjC":"close","AdjVo":"volume","Va":"value"})
    b["date"] = pd.to_datetime(b.date).astype("datetime64[ns]"); b["ticker"] = np.where(b.code.str[4] == "0", b.code.str[:4], b.code) + ".T"   # 優先株等(末尾≠0)は別銘柄
    m = pd.DataFrame(requests.get("https://api.jquants.com/v2/equities/master", headers={"x-api-key": "proxy-injected"}, timeout=60).json()["data"])
    m["ticker"] = np.where(m.Code.str[4] == "0", m.Code.str[:4], m.Code) + ".T"
    b = b[b.code.str[4] == "0"]   # 普通株のみ
    etf = set(m[m.S33 == "9999"].ticker); b = b[~b.ticker.isin(etf)]
    sec = m.drop_duplicates("ticker").set_index("ticker")[["S33","S17","MktNm","ScaleCat"]]
    b = b.drop_duplicates(["ticker","date"])
    return b.dropna(subset=["close"]), sec
def day_feats(p):
    """週次モデル用の市場・業種・横断特徴量（全銘柄ベース）— 学習と実運用で共通"""
    g = p.groupby("date")
    p["breadth25"] = g.d_ma25.transform(lambda x: (x > 0).mean())
    liq = p.val20 > 1e8
    f15 = p[liq].groupby("date").d_ma25.apply(lambda x: (x < -0.15).mean())
    day = pd.DataFrame({"f15": f15, "brd": p.groupby("date").breadth25.first()})
    day["f15max10"] = day.f15.rolling(10).max(); day["brdmin10"] = day.brd.rolling(10).min()
    p = p.merge(day[["f15","f15max10","brdmin10"]], left_on="date", right_index=True, how="left")
    p["sec_r5"] = p.groupby(["date","S33"]).r5.transform("mean"); p["rel_sec5"] = p.r5 - p.sec_r5
    g = p.groupby("date"); p["xs_r5_rank"] = g.r5.rank(pct=True); p["xs_r20_rank"] = g.r20.rank(pct=True)
    return p
if __name__ == "__main__":
    b, sec = load_bars(); print("bars", b.shape, b.ticker.nunique())
    rows = []
    for t, g in b.groupby("ticker"):
        if len(g) < 120: continue
        x = per_stock(g.drop(columns=["code"]), 10); x["ticker"] = t; x["val20"] = g.value.rolling(20).mean().values; rows.append(x)
    p = pd.concat(rows, ignore_index=True)
    p = p.merge(sec, left_on="ticker", right_index=True, how="left")
    p = day_feats(p)
    p = add_exit_returns(p)
    for tp, sl in [(0.03,0.10),(0.05,0.10),(0.03,0.07),(0.08,0.10)]: p = add_exit_sl(p, tp, sl)
    p.to_parquet("data/jq_panel.parquet"); print(p.shape)
