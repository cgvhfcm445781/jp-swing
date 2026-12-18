import sys; sys.path.insert(0,"src")
import pandas as pd, numpy as np
from common import dedupe
def weekly_pick(o, thr=None, col="score", k=1, mode="seq"):
    """mode=seq: 週内で最初にscore>=thrの日に上位k銘柄を買う（その週はそれで終了）。thr=Noneなら毎週 週初日の上位k"""
    o = o.copy(); o["wk"] = o.date.dt.to_period("W")
    top = o.sort_values(["date", col], ascending=[True, False]).groupby("date").head(k)
    if thr is None:
        first = top.groupby("wk").date.transform("min"); return top[top.date == first]
    hit = top[top[col] >= thr]
    firstday = hit.groupby("wk").date.transform("min")
    return hit[hit.date == firstday]
def report(s, r="x4", label=""):
    s = s.dropna(subset=[r]); y = s.date.dt.year
    per_year = len(s) / max(1, (s.date.max() - s.date.min()).days / 365.25)
    print(f"{label:28s} n={len(s):4d} ({per_year:4.1f}/年) win={(s[r]>0).mean():.3f} mean={s[r].mean():+.4f} | 2010-18 win={(s[y<2019][r]>0).mean():.2f} m={s[y<2019][r].mean():+.3f} | 2019- win={(s[y>=2019][r]>0).mean():.2f} m={s[y>=2019][r].mean():+.3f}")
if __name__ == "__main__":
    o = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else "data/oos_global.parquet")
    for r in ["x3","x4","x5"]:
        report(weekly_pick(o), r, f"毎週月曜 top1 [{r}]")
    qs = o.groupby("date").score.max()
    for q in [0.5, 0.7, 0.8, 0.9]:
        thr = qs.quantile(q)
        for r in ["x3","x4"]:
            report(weekly_pick(o, thr), r, f"top1 score>q{q:.2f} [{r}]")
