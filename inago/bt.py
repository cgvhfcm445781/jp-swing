"""出口シミュレータ(numba)。1銘柄1シグナル=1トレード。値はすべて調整後。損切り優先(保守的)"""
import numpy as np, pandas as pd
from numba import njit
@njit
def sim(code, O, H, L, C, sig, off_open, tp, sl, hold, trail, dip, close_tp, tpnext):
    """sig行の翌日寄付で買い(off_open=1)／sig日の引けで買い(off_open=0)。dip<0: 翌日に前日終値*(1+dip)の指値買い
    tp: 指値利確, sl: 逆指値, trail: 高値(前日まで)からの下落率, hold: 保有日数(引けで手仕舞い; 0=当日引け)
    close_tp: 終値がこれ以上なら翌寄付で売り  tpnext=1: 期限も翌寄付  tpnext=2: 引け買い→翌寄付売り"""
    n = len(sig); R = np.full(n, np.nan); D = np.zeros(n, np.int32); N = len(C)
    for k in range(n):
        i = sig[k]; cd = code[i]
        if off_open == 0: e = C[i]; j0 = i + 1
        else:
            j0 = i + 1
            if j0 >= N or code[j0] != cd or not (O[j0] > 0): continue
            e = O[j0]
            if dip < 0:
                lim = C[i] * (1 + dip)
                if O[j0] <= lim: e = O[j0]
                elif L[j0] < lim: e = lim          # 指値を割り込んだときだけ約定
                else: continue
        st = e * (1 - sl); pk = e; out = np.nan; last = np.nan
        for h in range(hold + 1 + (0 if off_open else 1)):
            j = j0 + h
            if j >= N or code[j] != cd: 
                out = last; break
            if not (C[j] > 0): continue
            first = (h == 0 and off_open == 1)
            if not first:
                if off_open == 0 and h == 0 and tpnext == 2: out = O[j]; break
                if O[j] <= st: out = O[j]; break
                if O[j] >= e * (1 + tp): out = O[j]; break
            if L[j] <= st: out = st; break
            if H[j] >= e * (1 + tp) and not (first and dip < 0 and e != O[j]): out = e * (1 + tp); break
            last = C[j]; D[k] = h
            if (h == hold + (0 if off_open else 1) - 0 and tpnext != 1) or C[j] >= e * (1 + close_tp) or (tpnext == 1 and h == hold):
                if tpnext != 1 and C[j] < e * (1 + close_tp): out = C[j]; break
                if j + 1 < N and code[j+1] == cd: out = O[j+1]
                else: out = C[j]
                break
            if H[j] > pk: pk = H[j]
            if trail > 0 and pk * (1 - trail) > st: st = pk * (1 - trail)
        R[k] = out / e - 1
    return R, D
class BT:
    def __init__(s, path="data/panel.parquet"):
        s.b = pd.read_parquet(path); b = s.b
        s.code = b.Code.astype("category").cat.codes.values.astype(np.int64)
        s.a = [b[c].values.astype(np.float64) for c in ("AdjO","AdjH","AdjL","AdjC")]
        # 翌日寄付がストップ高で張り付き(O==H==L かつUL)なら買えない
        b["n_same"] = b.Code.shift(-1) == b.Code
        nb = ((b.UL.shift(-1) == 1) & (b.O.shift(-1) >= b.pc.shift(-1) + b.lim.shift(-1)*0.98)) | ~b.n_same
        b["nobuy"] = nb.values
        b["ngap"] = np.where(b.n_same, b.AdjO.shift(-1) / b.AdjC - 1, np.nan)
    def run(s, mask, entry="open", tp=9, sl=0.1, hold=5, trail=0, dip=0, close_tp=9, tpnext=0, cost=0.003):
        b = s.b; m = np.asarray(mask) & (b.C.values > 0)
        m &= ~b.nobuy.values if entry == "open" else (b.lockU.values == 0)
        sig = np.flatnonzero(m)
        R, D = sim(s.code, *s.a, sig, 1 if entry == "open" else 0, tp, sl, hold, trail, dip, close_tp, tpnext)
        t = b.iloc[sig][["Date","Code","di"]].copy(); t["ret"] = R - cost; t["days"] = D
        return t.dropna(subset=["ret"])
def stat(t, by=None):
    f = lambda x: pd.Series(dict(n=len(x), win=(x.ret>0).mean()*100, avg=x.ret.mean()*100, med=x.ret.median()*100, W=x.ret[x.ret>0].mean()*100, L=x.ret[x.ret<=0].mean()*100, worst=x.ret.min()*100, days=x.Date.nunique()))
    return f(t).round(2) if by is None else pd.DataFrame({k: f(x) for k, x in t.groupby(by)}).T.round(2)
