import pandas as pd, numpy as np
def honest_pick(q, qq, k=3, warm=60):
    """各日の閾値 = それ以前の日次最高スコアの分位点（先読みなし）。週内で最初に閾値超えの日に上位k銘柄"""
    q = q.copy(); q["wk"] = q.date.dt.to_period("W")
    dmax = q.groupby("date").score.max()
    thr = dmax.expanding(warm).quantile(qq).shift(1)
    top = q.sort_values(["date","score"], ascending=[True,False]).groupby("date").head(k)
    top = top[top.score >= top.date.map(thr)]
    first = top.groupby("wk").date.transform("min"); return top[top.date == first]

def gated_pick(q, qq, k=3, warm=60, col="score"):
    """日の最高スコアが閾値(過去分布の分位点)を超えた週内最初の日に、上位k銘柄を必ず買う"""
    q = q.copy(); q["wk"] = q.date.dt.to_period("W")
    dmax = q.groupby("date")[col].max(); thr = dmax.expanding(warm).quantile(qq).shift(1)
    ok = dmax[dmax >= thr].index
    top = q[q.date.isin(ok)].sort_values(["date", col], ascending=[True, False]).groupby("date").head(k)
    first = top.groupby("wk").date.transform("min"); return top[top.date == first]
