import sys; sys.path.insert(0,"src")
import pandas as pd
from jq_model import walk_forward
p = pd.read_parquet("data/jq_panel_f.parquet"); p = p[p.val20 > 5e8]
o, imp = walk_forward(p, "x3", kind="reg"); o.to_parquet("data/oos_jq_x3_liq.parquet"); print("saved")
