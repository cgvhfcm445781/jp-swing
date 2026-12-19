import sys; sys.path.insert(0,"src")
import pandas as pd
from jq_model import walk_forward, feats
import jq_model
from investor_feats import attach
p = pd.read_parquet("data/jq_panel_f.parquet").merge(pd.read_parquet("data/tdnet_feats.parquet"), on=["ticker","date"], how="left")
q = pd.read_parquet("data/jq_panel.parquet", columns=["ticker","date","s3_10"])
p = p.drop(columns=["s3_10"], errors="ignore").merge(q, on=["ticker","date"], how="left")
p = attach(p)
_f = jq_model.feats; jq_model.feats = lambda d: _f(d) + [c for c in d.columns if c.startswith("iv_")]
o, imp = walk_forward(p, "s3_10", kind="reg"); o.to_parquet("data/oos_iv_s3_10.parquet")
print("iv feats rank:", {k: int(v) for k, v in imp.items() if k.startswith("iv_")}, flush=True)
