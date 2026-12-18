import sys; sys.path.insert(0,"src")
import pandas as pd, numpy as np
from weekly_eval import weekly_pick
from paths import _prices
COST=0.002
def paths_ohlc(s, H=10):
    P=_prices(); n=len(s); O=np.full((n,H+1),np.nan); Hh=O.copy(); L=O.copy(); C=O.copy()
    for i,(t,d) in enumerate(zip(s.ticker.values, s.date.values)):
        g=P[t]; k=g.index.searchsorted(d, side="right"); seg=g.iloc[k:k+H+1]; m=len(seg)
        O[i,:m]=seg.open; Hh[i,:m]=seg.high; L[i,:m]=seg.low; C[i,:m]=seg.close
    return O,Hh,L,C
def sim(O,Hh,L,C,tp=None,ctp=None,sl=None,H=10):
    e=O[:,0]; r=np.full(len(e),np.nan)
    for i in range(len(e)):
        for k in range(H):
            if np.isnan(C[i,k]): break
            if sl and L[i,k]/e[i]-1<=-sl: r[i]=min(O[i,k]/e[i]-1,-sl) if k>0 else -sl; break
            if tp and Hh[i,k]/e[i]-1>=tp: r[i]=max(O[i,k]/e[i]-1,tp) if k>0 else tp; break
            if ctp and C[i,k]/e[i]-1>=ctp:
                r[i]=(O[i,k+1] if k+1<=H and not np.isnan(O[i,k+1]) else C[i,k])/e[i]-1; break
        else:
            r[i]=(O[i,H] if not np.isnan(O[i,H]) else C[i,H-1])/e[i]-1
    return r-COST
if __name__=="__main__":
    o=pd.read_parquet(sys.argv[1]); s=weekly_pick(o,None,k=3).reset_index(drop=True)
    O,Hh,L,C=paths_ohlc(s,10); y=s.date.dt.year.values
    rows=[]
    for tp in [None,0.04,0.06,0.08,0.10]:
        for ctp in [None,0.02,0.03,0.05,0.08]:
            if tp and ctp: continue
            for sl in [None,0.05,0.08]:
                for H in [5,7,10]:
                    r=sim(O,Hh,L,C,tp,ctp,sl,H)
                    rows.append(dict(tp=tp,ctp=ctp,sl=sl,H=H,win=(r>0).mean(),mean=np.nanmean(r),win19=(r[y>=2019]>0).mean(),mean19=np.nanmean(r[y>=2019])))
    X=pd.DataFrame(rows); pd.set_option("display.width",200)
    print(X.sort_values("mean",ascending=False).head(12).round(4).to_string())
    print(X.sort_values("win",ascending=False).head(8).round(4).to_string())
