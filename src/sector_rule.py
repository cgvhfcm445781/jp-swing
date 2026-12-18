import sys; sys.path.insert(0,"src")
import pandas as pd, numpy as np
from common import dedupe
COST=0.002
def load_prices():
    y = pd.read_parquet("data/prices.parquet"); y.columns=[c.lower() for c in y.columns]; y["date"]=y.date.astype("datetime64[ns]"); y=y[y.date<"2022-01-01"]
    j = pd.read_parquet("data/jq_panel.parquet", columns=["ticker","date","open","high","low","close"]); j["date"]=j.date.astype("datetime64[ns]")
    a = pd.concat([y[["ticker","date","open","high","low","close"]], j]).drop_duplicates(["ticker","date"]).sort_values(["ticker","date"])
    return {t: g.set_index("date") for t, g in a.groupby("ticker")}
def sim(s, P, tp=0.03, sl=0.10, H=10):
    R=[]
    for t,d in zip(s.ticker,s.date):
        g=P.get(t)
        if g is None: R.append(np.nan); continue
        k=g.index.searchsorted(d,side="right"); seg=g.iloc[k:k+H+1]
        if len(seg)<2: R.append(np.nan); continue
        e=seg.open.iloc[0]; stop=e*(1-sl) if sl else -1; r=None
        for j in range(min(H,len(seg))):
            if j>0 and seg.open.iloc[j]<=stop: r=seg.open.iloc[j]/e-1; break
            if seg.low.iloc[j]<=stop: r=-sl; break
            if seg.close.iloc[j]/e-1>=tp: r=(seg.open.iloc[j+1] if j+1<len(seg) else seg.close.iloc[j])/e-1; break
        if r is None: r=(seg.open.iloc[H] if len(seg)>H else seg.close.iloc[-1])/e-1
        R.append(r-COST)
    return np.array(R)
def signals(p, sd=-0.10, sr=0.02, d25=-0.15, k=3):
    m=(p.sec_d25<sd)&(p.sec_r1>sr)&(p.d_ma25<d25)
    return p[m].sort_values(["date","d_ma25"]).groupby("date").head(k)
if __name__=="__main__":
    p = pd.read_parquet("data/combo_panel.parquet", columns=["ticker","date","S33","d_ma25","r1","val20","f15max10","brdmin10","rk_val"])
    p = p[(p.val20>3e8)&p.S33.notna()&(p.S33!="9999")]
    g = p.groupby(["date","S33"]); p["sec_d25"]=g.d_ma25.transform("median"); p["sec_r1"]=g.r1.transform("median"); p["sec_n"]=g.d_ma25.transform("size")
    p = p[p.sec_n>=8]
    n = pd.read_parquet("data/n225_ohlc.parquet"); n.index=n.index.astype("datetime64[ns]"); p["n225_r1"]=p.date.map(n.close.pct_change())
    P = load_prices()
    crash = p[(p.f15max10>0.05)&(p.brdmin10<0.30)&(p.n225_r1>0.015)&(p.d_ma25<-0.20)&(p.rk_val<=400)].sort_values(["date","d_ma25"]).groupby("date").head(5)
    rows=[]
    for sd in [-0.08,-0.10,-0.12]:
        for sr in [0.02,0.03]:
            for d25 in [-0.12,-0.15]:
                sec = signals(p,sd,sr,d25)
                u = dedupe(pd.concat([crash.assign(src="crash"), sec.assign(src="sector")]).sort_values(["date","src"]).drop_duplicates(["ticker","date"]))
                for tp, sl in [(0.03,0.10),(0.05,0.10),(0.08,0.10)]:
                    r = sim(u,P,tp,sl); y=u.date.dt.year.values; ok=~np.isnan(r)
                    rows.append(dict(sd=sd,sr=sr,d25=d25,tp=tp,n=ok.sum(),per_year=ok.sum()/21,weeks=u.date.dt.to_period("W").nunique()/21,
                        win=(r[ok]>0).mean(),mean=r[ok].mean(),worst=r[ok].min(),win19=(r[ok&(y>=2019)]>0).mean(),mean19=r[ok&(y>=2019)].mean()))
    X=pd.DataFrame(rows); pd.set_option("display.width",200); print(X.round(3).to_string())
    X.to_csv("results/sector_rule.csv",index=False)
