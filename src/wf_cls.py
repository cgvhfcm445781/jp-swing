import sys; sys.path.insert(0, "src")
import pandas as pd, numpy as np, lightgbm as lgb
from wf_global import feats
p = pd.read_parquet("data/panel4.parquet"); F = feats(p)
tgt = sys.argv[1] if len(sys.argv) > 1 else "x3"
out = []
for yr in range(2010, p.date.dt.year.max() + 1):
    tr = p[(p.date < pd.Timestamp(f"{yr}-01-01") - pd.Timedelta(days=20)) & p[tgt].notna()].sample(frac=1, random_state=yr).head(700000)
    m = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=63, min_child_samples=300, subsample=0.7, subsample_freq=1,
                           colsample_bytree=0.6, reg_lambda=10, verbose=-1)
    m.fit(tr[F], (tr[tgt] > 0.0).astype(int))
    t = p[p.date.dt.year == yr].copy(); t["score"] = m.predict_proba(t[F])[:, 1]
    out.append(t[["date","ticker","score","x3","x4","x5","xhold10","x4_hold","atr"]])
pd.concat(out).to_parquet(f"data/oos_cls_{tgt}.parquet"); print("ok")
