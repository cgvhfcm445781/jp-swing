"""J-Quants全銘柄モデル: テクニカル+チャート線+決算イベント+海外指標+業種相対 → 週3銘柄"""
import sys; sys.path.insert(0, "src")
import pandas as pd, numpy as np, lightgbm as lgb
from chartlines import swing_lows_trendline, horizontal
from overnight import global_feats, align_to_jp
from wf_global import GK
BASE = ["d_ma5","d_ma25","d_ma75","d_ma200","ma200_slope","r1","r3","r5","r10","r20","r60","rsi2","rsi3","rsi14","atr","vol20",
        "vratio","dd52","bb","clv","down_streak","gap","breadth25","f15","f15max10","brdmin10","rel_sec5","sec_r5","xs_r5_rank","xs_r20_rank"]
def add_chart(p):
    out = []
    for t, g in p.groupby("ticker", sort=False):
        g = g.sort_values("date"); tl, sl = swing_lows_trendline(g.low, g.close); g["d_tl"] = tl; g["tl_slope"] = sl
        g["d_hz"] = horizontal(g.high, g.close); out.append(g)
    return pd.concat(out, ignore_index=True)
def add_events(p):
    e = pd.read_parquet("data/events.parquet"); e["ticker"] = e.code + ".T"
    e["avail"] = (e.dt + pd.to_timedelta(np.where(e.after_close, 0, 0), unit="D")).astype("datetime64[ns]")  # 開示日の引け後に判断可能
    e = e.replace([np.inf, -np.inf], np.nan)
    cols = ["rev_op","yoy_op","prog","guide_g"]
    e = e.sort_values("avail")[["ticker","avail","is_rev"] + cols]
    p = p.sort_values("date")
    m = pd.merge_asof(p, e.rename(columns={"avail":"ev_date"}), left_on="date", right_on="ev_date", by="ticker", direction="backward")
    m["days_since_ev"] = (m.date - m.ev_date).dt.days
    for c in cols: m[c] = m[c].clip(-3, 3)
    return m
def add_global(p):
    dates = np.sort(p.date.unique()); nxt = pd.Series(dates[1:], index=dates[:-1])
    f = global_feats(pd.read_parquet("data/global.parquet"))
    keep = [f"{k}_r1" for k in GK] + [f"{k}_r5" for k in ["spx","sox","usdjpy","nifty","us10y","oil"]] + ["vix_lvl","vix_chg"]
    on = align_to_jp(f[keep], nxt.values); on.index = nxt.index; on.columns = ["on_" + c for c in on.columns]
    return p.merge(on, left_on="date", right_index=True, how="left")
def feats(p):
    return BASE + ["d_tl","tl_slope","d_hz","wd","rev_op","yoy_op","prog","guide_g","days_since_ev","is_rev","logval","S33c"] + [c for c in p.columns if c.startswith("on_") or c.startswith("td_")]
def prepare():
    p = pd.read_parquet("data/jq_panel.parquet")
    p = p[(p.val20 > 1e8) & (p.r1.abs() < 0.5) & p.close.gt(0)]
    p = add_chart(p); p = add_events(p); p = add_global(p)
    p["wd"] = p.date.dt.dayofweek; p["logval"] = np.log10(p.val20); p["S33c"] = pd.to_numeric(p.S33, errors="coerce")
    p["is_rev"] = p.is_rev.astype(float)
    p.to_parquet("data/jq_panel_f.parquet"); return p
def walk_forward(p, target="x3", start="2024-01-01", kind="reg"):
    F = feats(p); p = p[p[target].notna() & (p[target].abs() < 0.8)]; out = []
    months = pd.period_range(start, p.date.max(), freq="Q")
    for q in months:
        s, e = q.start_time, q.end_time
        tr = p[p.date < s - pd.Timedelta(days=20)]
        if kind == "reg":
            m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=63, min_child_samples=300, subsample=0.7, subsample_freq=1,
                                  colsample_bytree=0.6, reg_lambda=10, verbose=-1).fit(tr[F], tr[target].clip(-0.25, 0.25))
            sc = lambda X: m.predict(X)
        else:
            m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=63, min_child_samples=300, subsample=0.7, subsample_freq=1,
                                   colsample_bytree=0.6, reg_lambda=10, verbose=-1).fit(tr[F], (tr[target] > 0).astype(int))
            sc = lambda X: m.predict_proba(X)[:, 1]
        t = p[(p.date >= s) & (p.date <= e)].copy(); t["score"] = sc(t[F])
        out.append(t[["date","ticker","score","x3","x4","x5","xhold10","s3_10","s5_10","s3_7","s8_10","atr","vol20","val20","S33"]]); print(q, len(tr), flush=True)
    imp = pd.Series(m.feature_importances_, F).sort_values(ascending=False)
    return pd.concat(out), imp
if __name__ == "__main__":
    p = prepare() if "prep" in sys.argv else pd.read_parquet("data/jq_panel_f.parquet")
    for tgt, kind in [(a, "reg") for a in (sys.argv[2:] or ["x3"])]:
        o, imp = walk_forward(p, tgt, kind=kind); o.to_parquet(f"data/oos_jq_{tgt}_{kind}.parquet")
        print(imp.head(20).to_string())
