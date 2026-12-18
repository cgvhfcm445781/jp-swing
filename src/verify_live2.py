import sys, os; sys.path.insert(0,"src")
import pandas as pd, numpy as np, lightgbm as lgb
import live2
os.environ["RUN_DATE"]="2026-12-18"
p, last, on = live2.build_live_panel("2026-12-18")
ref = pd.read_parquet("data/jq_panel_f.parquet"); ref = ref[ref.date == last]
bst = lgb.Booster(model_file="models/lgb_x3.txt"); F = [f for f in bst.feature_name() if not f.startswith("on_")]
m = p.merge(ref, on="ticker", suffixes=("_l","_r"))
print("共通銘柄", len(m), "/ live", len(p), "/ ref", len(ref))
bad = []
for f in F:
    a, b = m[f+"_l"].astype(float), m[f+"_r"].astype(float)
    ok = np.isclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True).mean()
    if ok < 0.99: bad.append((f, round(ok,3)))
print("一致率99%未満の特徴量:", bad if bad else "なし")
