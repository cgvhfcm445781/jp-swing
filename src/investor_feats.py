"""投資部門別売買（週次）→ 日次特徴量（公表日以降に利用可能）"""
import pandas as pd, numpy as np
def build():
    it = pd.read_parquet("data/investor_types.parquet")
    it = it[it.Section == "TokyoNagoya"].copy() if (it.Section == "TokyoNagoya").any() else it
    it["pub"] = pd.to_datetime(it.PubDate).astype("datetime64[ns]"); it = it.sort_values("pub")
    f = pd.DataFrame({"pub": it.pub})
    tot = it.TotTot.replace(0, np.nan)
    for k, n in [("Frgn","frgn"),("Ind","ind"),("TrstBnk","trust"),("BusCo","busco"),("InvTr","invtr"),("Prop","prop")]:
        f[f"iv_{n}"] = (it[f"{k}Bal"] / tot).values
        f[f"iv_{n}4"] = pd.Series(f[f"iv_{n}"].values).rolling(4).mean().values
        f[f"iv_{n}_z"] = ((f[f"iv_{n}"] - f[f"iv_{n}"].rolling(26, min_periods=8).mean()) / f[f"iv_{n}"].rolling(26, min_periods=8).std()).values
    return f.dropna(subset=["iv_frgn"])
def attach(p):
    f = build(); p = p.sort_values("date")
    return pd.merge_asof(p, f.rename(columns={"pub": "iv_pub"}), left_on="date", right_on="iv_pub", direction="backward").drop(columns=["iv_pub"])
if __name__ == "__main__":
    f = build(); print(f.tail(3).round(4).to_string())
    n = pd.read_parquet("data/n225_ohlc.parquet"); n.index = n.index.astype("datetime64[ns]")
    d = pd.DataFrame({"date": n.index, "fwd10": n.close.shift(-10).values / n.open.shift(-1).values - 1})
    d = attach(d[d.date >= "2022-01-01"]).dropna()
    for c in ["iv_frgn","iv_frgn4","iv_frgn_z","iv_ind","iv_ind_z","iv_trust","iv_busco","iv_busco_z"]:
        d["q"] = pd.qcut(d[c], 5, labels=False, duplicates="drop")
        print(c, "5分位別 日経10日後リターン(上昇率):", " ".join(f"{a:+.3f}({b:.2f})" for a, b in zip(d.groupby("q").fwd10.mean(), d.groupby("q").fwd10.apply(lambda x: (x > 0).mean()))))
