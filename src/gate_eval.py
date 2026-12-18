import sys; sys.path.insert(0,"src")
import pandas as pd, numpy as np
def pick(q, qq, k=3, warm=60, sector_div=False):
    q=q.copy(); q["wk"]=q.date.dt.to_period("W")
    dmax=q.groupby("date").score.apply(lambda x: x.nlargest(k).mean()); thr=dmax.expanding(warm).quantile(qq).shift(1)
    ok=dmax[dmax>=thr].index; z=q[q.date.isin(ok)].sort_values(["date","score"],ascending=[True,False])
    if sector_div: z=z.drop_duplicates(["date","S33"])
    top=z.groupby("date").head(k); first=top.groupby("wk").date.transform("min"); return top[top.date==first]
def rep(s,lab,r="x3"):
    s=s[s.date>="2024-04-01"]; nw=s.wk.nunique(); y=s.date.dt.year
    print(f"{lab:30s} 週{nw}/142({nw/142:.0%}) n={len(s)} win={(s[r]>0).mean():.3f} mean={s[r].mean():+.4f} | "+" ".join(f"{k}:{(s[y==k][r]>0).mean():.2f}/{s[y==k][r].mean():+.3f}" for k in (2024,2025,2026)))
if __name__=="__main__":
    o=pd.read_parquet(sys.argv[1]); o["date"]=o.date.astype("datetime64[ns]")
    for liq in [3e8,1e9]:
        q=o[o.val20>liq]
        for qq in [0.0,0.3,0.5,0.6,0.7]:
            rep(pick(q,qq),f"val>{liq:.0e} q{qq}"); 
        rep(pick(q,0.6,sector_div=True),f"val>{liq:.0e} q0.6 業種分散")
