import sys; sys.path.insert(0, "src")
import pandas as pd, numpy as np, lightgbm as lgb
from overnight import global_feats, align_to_jp
from model import FEATS
GK = ["spx","ndx","sox","rut","vix","usdjpy","us10y","nifty","hsi","shc","nkd","ewj","xlk","xlf","xle","xli","smh","gold","oil","copper","dax"]
def build():
    p = pd.read_parquet("data/panel3.parquet")
    p["date"] = p.date.astype("datetime64[ns]")
    dates = np.sort(p.date.unique()); nxt = pd.Series(dates[1:], index=dates[:-1])  # t -> t+1
    f = global_feats(pd.read_parquet("data/global.parquet"))
    keep = [f"{k}_r1" for k in GK] + [f"{k}_r5" for k in ["spx","sox","usdjpy","nifty","us10y","oil"]] + ["vix_lvl","vix_chg"]
    on = align_to_jp(f[keep], nxt.values)           # 寄付前（t+1朝）に入手可能な海外データ
    on.index = nxt.index; on.columns = ["on_" + c for c in on.columns]
    p = p.merge(on, left_on="date", right_index=True, how="left")
    day = pd.read_parquet("data/day.parquet"); day.index = day.index.astype("datetime64[ns]")
    p = p.merge(day[["f15","f10","frsi"]].add_prefix("day_"), left_on="date", right_index=True, how="left")
    return p
GF = None
def feats(p):
    return FEATS + [c for c in p.columns if c.startswith("on_") or c.startswith("day_")] + ["f15max10","brdmin10","n225_r1"]
def walk_forward(p, target="x4", start=2010):
    F = feats(p); out = []
    for yr in range(start, p.date.dt.year.max() + 1):
        tr = p[(p.date < pd.Timestamp(f"{yr}-01-01") - pd.Timedelta(days=20)) & p[target].notna()]
        tr = tr.sample(min(len(tr), 700000), random_state=yr)
        y = tr[target].clip(-0.2, 0.2)
        m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=63, min_child_samples=300, subsample=0.7, subsample_freq=1,
                              colsample_bytree=0.6, reg_lambda=10, verbose=-1)
        m.fit(tr[F], y)
        t = p[p.date.dt.year == yr].copy(); t["score"] = m.predict(t[F]); out.append(t[["date","ticker","score","x3","x4","x5","xhold10","x4_hold","atr"]])
        print(yr, flush=True)
    imp = pd.Series(m.feature_importances_, F).sort_values(ascending=False)
    return pd.concat(out), imp
if __name__ == "__main__":
    p = build(); p.to_parquet("data/panel4.parquet")
    oos, imp = walk_forward(p); oos.to_parquet("data/oos_global.parquet")
    print(imp.head(25).to_string())
