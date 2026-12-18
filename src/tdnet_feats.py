"""適時開示を銘柄×日の特徴量に（直近5日/20日にその種類の開示があったか、開示件数）"""
import sys; sys.path.insert(0, "src")
import pandas as pd, numpy as np
from tdnet_study import load_tdnet, tag, CATS
def build(p):
    t = tag(load_tdnet())
    pre = t.pub.dt.hour < 9
    t["key"] = np.where(pre, t.pub.dt.normalize() - pd.Timedelta(days=1), t.pub.dt.normalize())
    t["key"] = pd.to_datetime(t.key).astype("datetime64[ns]")
    keys = p[["ticker", "date"]].drop_duplicates().sort_values(["ticker", "date"])
    out = keys.copy()
    for k in list(CATS) + ["any"]:
        ev = t if k == "any" else t[t[k]]
        ev = ev.groupby(["ticker", "key"]).size().rename("n").reset_index().sort_values("key")
        m = pd.merge_asof(keys.sort_values("date"), ev.rename(columns={"key": "date"}), on="date", by="ticker", direction="backward")
        # 直近の該当開示からの経過日数
        last = pd.merge_asof(keys.sort_values("date"), ev.assign(evd=ev.key).rename(columns={"key": "date"})[["ticker","date","evd"]],
                             on="date", by="ticker", direction="backward")
        out = out.merge(last.rename(columns={"evd": f"td_{k}"}), on=["ticker", "date"], how="left")
        out[f"td_{k}"] = (out.date - out[f"td_{k}"]).dt.days.clip(upper=400)
    return out
if __name__ == "__main__":
    p = pd.read_parquet("data/jq_panel_f.parquet", columns=["ticker", "date"])
    f = build(p); f.to_parquet("data/tdnet_feats.parquet"); print(f.shape); print(f.describe().T.head(16))
