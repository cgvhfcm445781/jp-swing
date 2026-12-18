import sys; sys.path.insert(0,"src")
import pandas as pd, numpy as np, lightgbm as lgb
from jq_model import feats
p = pd.read_parquet("data/combo_panel.parquet")
F = feats(p); tgt = sys.argv[1] if len(sys.argv) > 1 else "x3"
p = p[p[tgt].notna() & (p[tgt].abs() < 0.8)]
out = []
for q in pd.period_range("2024-01-01", p.date.max(), freq="Q"):
    s, e = q.start_time, q.end_time
    tr = p[p.date < s - pd.Timedelta(days=20)]
    tr = tr.sample(min(len(tr), 1500000), random_state=q.ordinal)
    m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=63, min_child_samples=500, subsample=0.7, subsample_freq=1,
                          colsample_bytree=0.6, reg_lambda=10, verbose=-1, n_jobs=-1).fit(tr[F], tr[tgt].clip(-0.25, 0.25))
    t = p[(p.date >= s) & (p.date <= e) & (p.src == 1)].copy(); t["score"] = m.predict(t[F])
    out.append(t[["date","ticker","score","x3","x4","x5","xhold10","atr","val20","S33"]]); print(q, len(tr), flush=True)
pd.concat(out).to_parquet(f"data/oos_combo_{tgt}.parquet")
print(pd.Series(m.feature_importances_, F).sort_values(ascending=False).head(15).to_string())
