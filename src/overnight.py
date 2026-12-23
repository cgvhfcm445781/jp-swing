"""海外指標(前夜)→ 当日の日本株の動きを予測できるか"""
import sys; sys.path.insert(0,"src")
import pandas as pd, numpy as np, yfinance as yf, logging
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
def global_feats(g):
    f = pd.DataFrame(index=g.index)
    for k in sorted({c[:-2] for c in g.columns}):
        c = g[f"{k}_c"].dropna()                     # 銘柄ごとに欠損日を除いてから計算（他市場の営業日でnanにしない）
        f[f"{k}_r1"] = c.pct_change(fill_method=None)
        f[f"{k}_r5"] = c.pct_change(5, fill_method=None)
    v = g.vix_c.dropna(); f["vix_lvl"] = v; f["vix_chg"] = v.diff()
    return f
def align_to_jp(f, jp_dates):
    """JP日tには、t-1日以前（暦日）の海外データのみ使う（米国引けは日本時間t日の朝）"""
    f = f.copy(); f.index = pd.to_datetime(f.index).astype("datetime64[ns]"); f.index.name = "gdate"
    f = f.ffill(limit=3)
    a = pd.merge_asof(pd.DataFrame({"date": pd.to_datetime(jp_dates).astype("datetime64[ns]")}).sort_values("date"),
                      f.reset_index().sort_values("gdate"),
                      left_on="date", right_on="gdate", allow_exact_matches=False)
    return a.set_index("date").drop(columns=["gdate"])
if __name__ == "__main__":
    g = pd.read_parquet("data/global.parquet"); f = global_feats(g)
    n = yf.download("^N225", start="2005-01-01", progress=False, auto_adjust=True)
    n.columns = [c[0].lower() for c in n.columns]
    n.to_parquet("data/n225_ohlc.parquet")
    jp = pd.DataFrame({"gap": n.open/n.close.shift()-1, "intra": n.close/n.open-1, "cc": n.close.pct_change()})
    A = align_to_jp(f, jp.index).join(jp)
    A = A[A.index >= "2008-01-01"]
    cols = [c for c in A.columns if c.endswith("_r1")]
    print("当日の日経 ギャップ/寄り→引け/前日比 と前夜の海外指標の相関（2008-）")
    C = A[cols+["gap","intra","cc"]].corr()[["gap","intra","cc"]].drop(["gap","intra","cc"]).sort_values("gap", ascending=False)
    print(C.round(3).head(15).to_string()); print(C.round(3).tail(5).to_string())
    A.to_parquet("data/overnight.parquet")
