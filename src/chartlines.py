"""チャートの線（トレンドライン・水平線）と曜日効果の検証"""
import numpy as np, pandas as pd
def swing_lows_trendline(low, close, look=120, piv=5):
    """直近look日のスイング安値(前後piv日で最安)のうち直近2点を結んだ上昇トレンドラインの当日値 / 終値との乖離"""
    L = low.values; n = len(L); out = np.full(n, np.nan); slope = np.full(n, np.nan)
    piv_idx = [i for i in range(piv, n - piv) if L[i] == L[i-piv:i+piv+1].min()]
    piv_idx = np.array(piv_idx)
    for t in range(n):
        ok = piv_idx[(piv_idx <= t - piv) & (piv_idx >= t - look)]   # 確定済みのピボットのみ（先読みなし）
        if len(ok) < 2: continue
        i1, i2 = ok[-2], ok[-1]
        if L[i2] <= L[i1]: continue          # 安値切り上げのときだけ上昇トレンドライン
        s = (L[i2] - L[i1]) / (i2 - i1); out[t] = L[i2] + s * (t - i2); slope[t] = s / L[i2]
    return close.values / out - 1, slope
def horizontal(high, close, look=60, piv=5):
    """直近の確定スイング高値（水平線）との乖離"""
    H = high.values; n = len(H); lvl = np.full(n, np.nan)
    piv_idx = np.array([i for i in range(piv, n - piv) if H[i] == H[i-piv:i+piv+1].max()])
    for t in range(n):
        ok = piv_idx[(piv_idx <= t - piv) & (piv_idx >= t - look)]
        if len(ok): lvl[t] = H[ok[-1]]
    return close.values / lvl - 1
if __name__ == "__main__":
    n = pd.read_parquet("data/n225_ohlc.parquet"); n = n[n.index >= "2006-01-01"].copy()
    n["cc_next"] = n.close.shift(-1) / n.close - 1; n["gap_next"] = n.open.shift(-1) / n.close - 1
    n["intra_next"] = n.close.shift(-1) / n.open.shift(-1) - 1; n["cc"] = n.close.pct_change(); n["intra"] = n.close / n.open - 1
    n["gap"] = n.open / n.close.shift() - 1
    wd = n.index.dayofweek; names = "月火水木金"
    print("== 曜日別（その日の値動き, 2006-2026） ==")
    t = pd.DataFrame({"前日比": n.cc, "寄付ギャップ": n.gap, "寄り→引け": n.intra}).groupby(wd).agg(["mean", lambda x: (x > 0).mean()])
    t.index = [names[i] for i in t.index]; t.columns = [f"{a}_{'平均' if b=='mean' else '上昇率'}" for a, b in t.columns]
    print((t * 100).round(3).to_string())
    for lab, sl in [("2006-2018", n.index < "2019"), ("2019-2026", n.index >= "2019")]:
        x = n[sl]; print(lab, "曜日別 前日比平均(%):", {names[k]: round(v * 100, 3) for k, v in x.cc.groupby(x.index.dayofweek).mean().items()})
    tl, s = swing_lows_trendline(n.low, n.close); n["d_tl"] = tl; n["hz"] = horizontal(n.high, n.close)
    n["fwd5"] = n.close.shift(-5) / n.close - 1; n["fwd10"] = n.close.shift(-10) / n.close - 1
    print("\n== 上昇トレンドラインとの乖離 → 翌日・5日・10日 ==")
    n["tl_bin"] = pd.cut(n.d_tl, [-1, -0.03, -0.01, 0, 0.01, 0.03, 0.06, 1])
    print(n.groupby("tl_bin", observed=True)[["cc_next", "fwd5", "fwd10"]].agg(["count", "mean", lambda x: (x > 0).mean()]).round(4).to_string())
    print("\n== 直近高値（水平線）との乖離 → 翌日・5日・10日 ==")
    n["hz_bin"] = pd.cut(n.hz, [-1, -0.08, -0.04, -0.01, 0, 0.01, 0.03, 1])
    print(n.groupby("hz_bin", observed=True)[["cc_next", "fwd5", "fwd10"]].agg(["count", "mean", lambda x: (x > 0).mean()]).round(4).to_string())
    print("\n全期間の平均: 翌日 %.4f (上昇率 %.3f) / 10日 %.4f (%.3f)" % (n.cc_next.mean(), (n.cc_next > 0).mean(), n.fwd10.mean(), (n.fwd10 > 0).mean()))
