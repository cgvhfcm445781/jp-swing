import sys; sys.path.insert(0,"src")
import pandas as pd, numpy as np
from gate_eval import pick
COST=0.002
b = pd.read_parquet("data/jq_panel.parquet", columns=["ticker","date","open","high","low","close"])
B = {t: g.sort_values("date").set_index("date") for t, g in b.groupby("ticker")}
def paths(s, H=10):
    n=len(s); O=np.full((n,H+1),np.nan); Hh=O.copy(); L=O.copy(); C=O.copy()
    for i,(t,d) in enumerate(zip(s.ticker, s.date)):
        g=B[t]; k=g.index.searchsorted(d, side="right"); seg=g.iloc[k:k+H+1]; m=len(seg)
        O[i,:m]=seg.open; Hh[i,:m]=seg.high; L[i,:m]=seg.low; C[i,:m]=seg.close
    return O,Hh,L,C
def sim(O,Hh,L,C,ctp=0.03,sl=None,csl=None,H=10):
    e=O[:,0]; r=np.full(len(e),np.nan)
    for i in range(len(e)):
        for k in range(H):
            if np.isnan(C[i,k]): r[i]=C[i,k-1]/e[i]-1 if k else 0; break
            if sl and L[i,k]/e[i]-1<=-sl: r[i]=(min(O[i,k]/e[i]-1,-sl) if k>0 else -sl); break       # 逆指値
            nxt = O[i,k+1] if not np.isnan(O[i,k+1]) else C[i,k]
            if csl and C[i,k]/e[i]-1<=-csl: r[i]=nxt/e[i]-1; break                                      # 終値で損切り→翌寄付
            if C[i,k]/e[i]-1>=ctp: r[i]=nxt/e[i]-1; break
        else: r[i]=(O[i,H] if not np.isnan(O[i,H]) else C[i,H-1])/e[i]-1
    return r-COST
if __name__=="__main__":
    o=pd.read_parquet(sys.argv[1]); o["date"]=o.date.astype("datetime64[ns]")
    s=pick(o[o.val20>1e9],float(sys.argv[2]) if len(sys.argv)>2 else 0.7); s=s[s.date>="2024-04-01"].reset_index(drop=True)
    O,Hh,L,C=paths(s); y=s.date.dt.year.values
    print("check x3 vs sim:", round(s.x3.mean(),4), round(np.nanmean(sim(O,Hh,L,C)),4))
    for ctp in [0.03,0.04,0.05]:
        for sl,csl in [(None,None),(0.08,None),(0.10,None),(0.15,None),(None,0.07),(None,0.10),(None,0.15)]:
            r=sim(O,Hh,L,C,ctp,sl,csl)
            print(f"利確{ctp:.0%} 逆指値{sl} 終値損切{csl}: win={(r>0).mean():.3f} mean={np.nanmean(r):+.4f} worst={np.nanmin(r):+.3f} | "+" ".join(f"{k}:{(r[y==k]>0).mean():.2f}/{np.nanmean(r[y==k]):+.3f}" for k in (2024,2025,2026)))
