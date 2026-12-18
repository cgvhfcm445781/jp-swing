import sys; sys.path.insert(0,"src")
import pandas as pd, numpy as np
o = pd.read_parquet(sys.argv[1]); o["date"]=o.date.astype("datetime64[ns]")
def honest_pick(q, qq, k=3, warm=60):
    """各日の閾値 = それ以前の日次最高スコアの分位点（先読みなし）。週内で最初に閾値超えの日に上位k銘柄"""
    q = q.copy(); q["wk"] = q.date.dt.to_period("W")
    dmax = q.groupby("date").score.max()
    thr = dmax.expanding(warm).quantile(qq).shift(1)
    top = q.sort_values(["date","score"], ascending=[True,False]).groupby("date").head(k)
    top = top[top.score >= top.date.map(thr)]
    first = top.groupby("wk").date.transform("min"); return top[top.date == first]
for liq in [3e8, 1e9]:
    q = o[o.val20 > liq]
    for qq in [0.3,0.4,0.5,0.6,0.7,0.8]:
        s = honest_pick(q, qq); s = s[s.date >= "2024-04-01"]; nw = s.wk.nunique(); tw = q[q.date>="2024-04-01"].date.dt.to_period("W").nunique()
        y = s.date.dt.year
        print(f"val>{liq:.0e} q{qq}: 買う週 {nw}/{tw} ({nw/tw:.0%}) n={len(s)} win={(s.x3>0).mean():.3f} mean={s.x3.mean():+.4f} | "
              + " ".join(f"{k}:{(s[y==k].x3>0).mean():.2f}/{s[y==k].x3.mean():+.3f}" for k in (2024,2025,2026)))

def gated_pick(q, qq, k=3, warm=60, col="score"):
    """日の最高スコアが閾値(過去分布の分位点)を超えた週内最初の日に、上位k銘柄を必ず買う"""
    q = q.copy(); q["wk"] = q.date.dt.to_period("W")
    dmax = q.groupby("date")[col].max(); thr = dmax.expanding(warm).quantile(qq).shift(1)
    ok = dmax[dmax >= thr].index
    top = q[q.date.isin(ok)].sort_values(["date", col], ascending=[True, False]).groupby("date").head(k)
    first = top.groupby("wk").date.transform("min"); return top[top.date == first]
if __name__ == "__main__" and len(sys.argv) > 2:
    print("--- 上位3銘柄を必ず買う方式 ---")
    for liq in [3e8, 1e9, 2e9]:
        q = o[o.val20 > liq]
        for qq in [0.0, 0.3, 0.5, 0.6, 0.7]:
            s = gated_pick(q, qq); s = s[s.date >= "2024-04-01"]; nw = s.wk.nunique(); tw = q[q.date>="2024-04-01"].date.dt.to_period("W").nunique(); y = s.date.dt.year
            print(f"val>{liq:.0e} q{qq}: 週 {nw}/{tw} ({nw/tw:.0%}) n={len(s)} win={(s.x3>0).mean():.3f} mean={s.x3.mean():+.4f} | "
                  + " ".join(f"{k}:{(s[y==k].x3>0).mean():.2f}/{s[y==k].x3.mean():+.3f}" for k in (2024,2025,2026)))
