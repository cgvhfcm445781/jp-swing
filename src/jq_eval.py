import sys; sys.path.insert(0,"src")
import pandas as pd, numpy as np
from weekly_eval import weekly_pick
o = pd.read_parquet(sys.argv[1]); o["date"]=o.date.astype("datetime64[ns]")
def rep(s, r, lab):
    s=s.dropna(subset=[r]); y=s.date.dt.year
    print(f"{lab:40s} n={len(s):4d} win={(s[r]>0).mean():.3f} mean={s[r].mean():+.4f} med={s[r].median():+.4f} | " + " ".join(f"{k}:{(s[y==k][r]>0).mean():.2f}/{s[y==k][r].mean():+.3f}" for k in (2024,2025,2026)))
print("base:", {r: (round((o[r]>0).mean(),3), round(o[r].mean(),4)) for r in ["x3","x5","xhold10"]})
for liq in [1e8, 3e8, 1e9]:
    q=o[o.val20>liq]
    for r in ["x3","x5","xhold10"]: rep(weekly_pick(q,None,k=3), r, f"毎週初日top3 val>{liq:.0e} [{r}]")
    qs=q.groupby("date").score.max()
    for qq in [0.5,0.8]: rep(weekly_pick(q,qs.quantile(qq),k=3),"x3",f"  top3 score>q{qq} val>{liq:.0e} [x3]")
