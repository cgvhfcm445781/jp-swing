import sys, os; sys.path.insert(0,"src")
import pandas as pd, numpy as np
from pick import gated_pick
files = [f for f in ["data/oos_jq_x3_reg.parquet","data/oos_jq_x3_cls.parquet","data/oos_jq_x5_reg.parquet","data/oos_jq_xhold10_reg.parquet"] if os.path.exists(f)]
base = None
for i, f in enumerate(files):
    o = pd.read_parquet(f); o["date"] = o.date.astype("datetime64[ns]")
    o[f"s{i}"] = o.groupby("date").score.rank(pct=True)
    base = o.drop(columns=["score"]) if base is None else base.merge(o[["date","ticker",f"s{i}"]], on=["date","ticker"])
S = [c for c in base.columns if c.startswith("s") and c[1:].isdigit()]
print("models:", files)
def run(o, col, lab):
    for liq in [1e9, 2e9]:
        q = o[o.val20 > liq]
        for qq in [0.0, 0.5, 0.6, 0.7]:
            s = gated_pick(q, qq, col=col); s = s[s.date >= "2024-04-01"]; nw = s.wk.nunique(); y = s.date.dt.year
            print(f"{lab} val>{liq:.0e} q{qq}: 週{nw}/142 ({nw/142:.0%}) n={len(s)} win={(s.x3>0).mean():.3f} mean={s.x3.mean():+.4f} | "
                  + " ".join(f"{k}:{(s[y==k].x3>0).mean():.2f}/{s[y==k].x3.mean():+.3f}" for k in (2024,2025,2026)))
# ランク平均（日内）と、ランクの積（両方高い銘柄）
base["ens"] = base[S].mean(axis=1); base["ensmin"] = base[S].min(axis=1)
# 日ごとのスコア強度（閾値判定用）は s0 の生スコアを使うのが本来だが、ここではランク平均の最大を代用
run(base, "ens", "ENS-mean")
run(base, "ensmin", "ENS-min ")
