"""Yahoo(2006-2021,大型402銘柄) + J-Quants(2022-,全銘柄) を同じ特徴量定義で結合"""
import sys; sys.path.insert(0,"src")
import pandas as pd, numpy as np, requests
from jq_model import add_chart, add_events, add_global, BASE
def market_feats(p):
    """市場全体の指標は「各日の売買代金上位400銘柄」で計算（両データで基準をそろえる）"""
    p["rk_val"] = p.groupby("date").val20.rank(ascending=False)
    big = p[p.rk_val <= 400]
    day = pd.DataFrame({"breadth25": big.groupby("date").d_ma25.apply(lambda x: (x > 0).mean()),
                        "f15": big.groupby("date").d_ma25.apply(lambda x: (x < -0.15).mean())})
    day["f15max10"] = day.f15.rolling(10).max(); day["brdmin10"] = day.breadth25.rolling(10).min()
    p = p.drop(columns=[c for c in ["breadth25","f15","f15max10","brdmin10"] if c in p.columns]).merge(day, left_on="date", right_index=True, how="left")
    p["sec_r5"] = p.groupby(["date","S33"]).r5.transform("mean"); p["rel_sec5"] = p.r5 - p.sec_r5
    g = p.groupby("date"); p["xs_r5_rank"] = g.r5.rank(pct=True); p["xs_r20_rank"] = g.r20.rank(pct=True)
    return p
if __name__ == "__main__":
    m = pd.DataFrame(requests.get("https://api.jquants.com/v2/equities/master", headers={"x-api-key":"proxy-injected"}, timeout=60).json()["data"])
    m = m[m.Code.str[4]=="0"]; s33 = dict(zip(m.Code.str[:4]+".T", m.S33))
    y = pd.read_parquet("data/panel3.parquet"); y["date"] = y.date.astype("datetime64[ns]")
    y = y[y.date < "2022-01-01"].copy(); y["val20"] = y.turnover; y["S33"] = y.ticker.map(s33)
    j = pd.read_parquet("data/jq_panel.parquet"); j = j[j.date >= "2022-01-01"]
    cols = list(set(BASE) - {"breadth25","f15","f15max10","brdmin10","sec_r5","rel_sec5","xs_r5_rank","xs_r20_rank"}) + ["ticker","date","open","high","low","close","val20","S33","x3","x4","x5","xhold10"]
    y = market_feats(y[cols]); j = market_feats(j[cols])
    p = pd.concat([y, j], ignore_index=True)
    p = p[(p.val20 > 1e8) & (p.r1.abs() < 0.5)]
    p = add_chart(p); p = add_events(p); p = add_global(p)
    p["wd"] = p.date.dt.dayofweek; p["logval"] = np.log10(p.val20); p["S33c"] = pd.to_numeric(p.S33, errors="coerce"); p["is_rev"] = p.is_rev.astype(float)
    p["src"] = np.where(p.date < "2022-01-01", 0, 1)
    p.to_parquet("data/combo_panel.parquet"); print(p.shape, p.groupby("src").size().to_dict())
