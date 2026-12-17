import numpy as np, pandas as pd
from common import COST
_pr = None
def _prices():
    global _pr
    if _pr is None:
        pr = pd.read_parquet("data/prices.parquet"); pr.columns = [c.lower() for c in pr.columns]
        _pr = {t: g.sort_values("date").set_index("date")[["open","high","low","close"]] for t, g in pr.groupby("ticker")}
    return _pr
def attach_paths(s, H=15):
    P = _prices(); hi = np.full((len(s), H), np.nan); cl = hi.copy(); lo = hi.copy(); eo = np.full(len(s), np.nan)
    for i, (t, d) in enumerate(zip(s.ticker.values, s.date.values)):
        g = P[t]; k = g.index.searchsorted(d)
        seg = g.iloc[k+1:k+1+H]
        if len(seg) == 0: continue
        eo[i] = seg.open.iloc[0]; n = len(seg)
        hi[i, :n] = seg.high.values/eo[i]-1; lo[i, :n] = seg.low.values/eo[i]-1; cl[i, :n] = seg.close.values/eo[i]-1
    return hi, lo, cl
def exit_ret(hi, lo, cl, tp=None, close_tp=None, sl=None, H=10):
    """tp: 指値利確(高値到達でtp約定) / close_tp: 終値がclose_tp以上で当日引け決済 / sl: 逆指値(安値到達でsl, 同日両方はslを優先=保守的)"""
    n = len(hi); r = np.full(n, np.nan); hold = np.full(n, H)
    for i in range(n):
        for k in range(H):
            if np.isnan(cl[i, k]): break
            if sl is not None and lo[i, k] <= -sl: r[i] = -sl; hold[i] = k+1; break
            if tp is not None and hi[i, k] >= tp: r[i] = tp; hold[i] = k+1; break
            if close_tp is not None and cl[i, k] >= close_tp: r[i] = cl[i, k]; hold[i] = k+1; break
        else:
            r[i] = cl[i, H-1]
        if np.isnan(r[i]):
            valid = cl[i, :H][~np.isnan(cl[i, :H])]; r[i] = valid[-1] if len(valid) else 0
    return r - COST, hold
