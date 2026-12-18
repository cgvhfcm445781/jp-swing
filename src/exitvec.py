import numpy as np, pandas as pd
COST = 0.002
def add_exit_returns(p, tps=(0.03, 0.04, 0.05), H=10, prefix="x"):
    """各行(シグナル日t)について: t+1寄付で買い → 終値>=買値*(1+tp)の翌寄付で売り / H日後の翌寄付で売り（コスト控除）"""
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = p.groupby("ticker", sort=False)
    O = {k: g.open.shift(-k).values for k in range(1, H + 2)}
    C = {k: g.close.shift(-k).values for k in range(1, H + 1)}
    entry = O[1]
    for tp in tps:
        r = np.full(len(p), np.nan); done = np.zeros(len(p), bool); hold = np.full(len(p), np.nan)
        for k in range(1, H + 1):
            hit = (~done) & (C[k] / entry - 1 >= tp)
            r[hit] = O[k + 1][hit] / entry[hit] - 1; hold[hit] = k; done |= hit
        rest = ~done; r[rest] = O[H + 1][rest] / entry[rest] - 1; hold[rest] = H
        p[f"{prefix}{int(tp*100)}"] = r - COST; p[f"{prefix}{int(tp*100)}_hold"] = hold
    p["xhold10"] = O[H + 1] / entry - 1 - COST
    return p

def add_exit_sl(p, tp=0.03, sl=0.10, H=10, name=None):
    """利確: 終値>=+tp → 翌寄付 / 損切り: 逆指値 -sl（寄付が下回れば寄付で約定=窓開けリスク込み）/ H日後翌寄付"""
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True); g = p.groupby("ticker", sort=False)
    O = {k: g.open.shift(-k).values for k in range(1, H + 2)}
    Lo = {k: g.low.shift(-k).values for k in range(1, H + 1)}
    C = {k: g.close.shift(-k).values for k in range(1, H + 1)}
    e = O[1]; stop = e * (1 - sl); r = np.full(len(p), np.nan); done = np.zeros(len(p), bool)
    for k in range(1, H + 1):
        gap = (~done) & (k > 1) & (O[k] <= stop)                 # 窓開けで損切りラインを下回って寄った
        r[gap] = O[k][gap] / e[gap] - 1; done |= gap
        hit = (~done) & (Lo[k] <= stop); r[hit] = -sl; done |= hit
        win = (~done) & (C[k] / e - 1 >= tp); r[win] = O[k + 1][win] / e[win] - 1; done |= win
    rest = ~done; r[rest] = O[H + 1][rest] / e[rest] - 1
    p[name or f"s{int(tp*100)}_{int(sl*100)}"] = r - COST
    return p
