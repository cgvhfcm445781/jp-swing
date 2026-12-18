import sys; sys.path.insert(0,"src")
import pandas as pd, numpy as np
from gate_eval import pick
o=pd.read_parquet(sys.argv[1]); o["date"]=o.date.astype("datetime64[ns]")
def rep(s,lab,r):
    s=s[s.date>="2024-04-01"]; nw=s.wk.nunique(); y=s.date.dt.year
    print(f"{lab:34s} 週{nw}/142({nw/142:.0%}) n={len(s)} win={(s[r]>0).mean():.3f} mean={s[r].mean():+.4f} worst={s[r].min():+.3f} | "+" ".join(f"{k}:{(s[y==k][r]>0).mean():.2f}/{s[y==k][r].mean():+.3f}" for k in (2024,2025,2026)))
for liq in [3e8,1e9]:
    for va in [None, 0.03, 0.025]:
        q=o[o.val20>liq]; q=q if va is None else q[q.vol20<va]
        for qq in [0.0,0.5,0.6,0.7]:
            for r in ["s3_10"]:
                rep(pick(q,qq),f"val>{liq:.0e} vol<{va} q{qq} [{r}]",r)
