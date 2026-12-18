import sys; sys.path.insert(0,"src")
import pandas as pd
from jq_model import walk_forward
p = pd.read_parquet("data/jq_panel_f.parquet"); f = pd.read_parquet("data/tdnet_feats.parquet")
p = p.merge(f, on=["ticker","date"], how="left")
q = pd.read_parquet("data/jq_panel.parquet", columns=["ticker","date","s3_10","s5_10","s3_7","s8_10"])
p = p.drop(columns=[c for c in ["s3_10","s5_10","s3_7","s8_10"] if c in p]).merge(q, on=["ticker","date"], how="left")
for tgt in sys.argv[1:]:
    o, imp = walk_forward(p, tgt, kind="reg"); o.to_parquet(f"data/oos_td_{tgt}.parquet")
    print(tgt, "top feats:", imp.head(25).to_dict(), flush=True)
