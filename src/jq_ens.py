import sys; sys.path.insert(0,"src")
import pandas as pd
from jq_model import walk_forward
p = pd.read_parquet("data/jq_panel_f.parquet")
for tgt, kind in [("x3","cls"), ("x5","reg"), ("xhold10","reg")]:
    o, imp = walk_forward(p, tgt, kind=kind); o.to_parquet(f"data/oos_jq_{tgt}_{kind}.parquet"); print("saved", tgt, kind, flush=True)
