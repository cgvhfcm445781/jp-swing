import sys; sys.path.insert(0, "src")
from common import *
def signals(p, mkt_d25=-0.05, brd=0.15, stk_d25=-0.15, rsi14=30, n225rsi2=None):
    mkt = (p.n225_d25 < mkt_d25) | (p.breadth25 < brd)
    if n225rsi2 is not None: mkt = mkt | (p.n225_rsi2 < n225rsi2)
    stk = (p.d_ma25 < stk_d25) & (p.rsi14 < rsi14)
    return p[mkt & stk]
def pick(s, topn=5):
    s = s.sort_values(["date", "d_ma25"]); return s.groupby("date").head(topn)
