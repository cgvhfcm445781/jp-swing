import sys, os; sys.path.insert(0,"src")
import pandas as pd, numpy as np
files = [f for f in ["data/oos_jq_x3_reg.parquet","data/oos_jq_x3_cls.parquet","data/oos_jq_x5_reg.parquet","data/oos_jq_xhold10_reg.parquet"] if os.path.exists(f)]
base=None
for i,f in enumerate(files):
    o=pd.read_parquet(f); o["date"]=o.date.astype("datetime64[ns]")
    o[f"raw{i}"]=o.score
    base = o.drop(columns=["score"]) if base is None else base.merge(o[["date","ticker",f"raw{i}"]],on=["date","ticker"])
R=[c for c in base.columns if c.startswith("raw")]
def pick(q, qq, sel, gate="raw0", k=3, warm=60, sector_div=False):
    q=q.copy(); q["wk"]=q.date.dt.to_period("W")
    dmax=q.groupby("date")[gate].apply(lambda x: x.nlargest(3).mean()); thr=dmax.expanding(warm).quantile(qq).shift(1)
    ok=dmax[dmax>=thr].index; z=q[q.date.isin(ok)].sort_values(["date",sel],ascending=[True,False])
    if sector_div: z=z.drop_duplicates(["date","S33"])
    top=z.groupby("date").head(k); first=top.groupby("wk").date.transform("min"); return top[top.date==first]
def rep(s,lab):
    s=s[s.date>="2024-04-01"]; nw=s.wk.nunique(); y=s.date.dt.year
    print(f"{lab:38s} 週{nw}/142({nw/142:.0%}) n={len(s)} win={(s.x3>0).mean():.3f} mean={s.x3.mean():+.4f} | "+" ".join(f"{k}:{(s[y==k].x3>0).mean():.2f}/{s[y==k].x3.mean():+.3f}" for k in (2024,2025,2026)))
for liq in [1e9]:
    q=base[base.val20>liq].copy()
    for i,c in enumerate(R): q[f"rk{i}"]=q.groupby("date")[c].rank(pct=True)
    K=[c for c in q.columns if c.startswith("rk")]; q["ens"]=q[K].mean(axis=1)
    for qq in [0.5,0.6,0.7]:
        rep(pick(q,qq,"raw0"),f"gate top3avg, sel raw0 q{qq}")
        rep(pick(q,qq,"ens"),f"gate top3avg, sel ens  q{qq}")
        rep(pick(q,qq,"raw0",sector_div=True),f"gate top3avg, sel raw0 sectdiv q{qq}")
