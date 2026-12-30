"""Yahoo全銘柄の修復: 負値/孤立した桁ズレ(5日中央値の2倍超・半値未満)を除去、値幅制限を超える段差は分割漏れとして連結"""
import pandas as pd,numpy as np
import sys;SRC,DST=(sys.argv[1:3] if len(sys.argv)>2 else ("data/yf_all.parquet","data/yf_clean.parquet"));d=pd.read_parquet(SRC).sort_values(["ticker","date"]).reset_index(drop=True);n0=len(d)
P=["open","high","low","close"]
for k in range(2):
    d=d[(d[P]>0).all(axis=1)&(d.value>0)]
    med=d.groupby("ticker").close.transform(lambda x:x.rolling(5,center=True,min_periods=3).median())
    ok=np.ones(len(d),bool)
    for c in P:q=(d[c]/med).values;ok&=(q>.5)&(q<2)
    d=d[ok]
pc=d.groupby("ticker").close.shift(1);q=(d.close/pc).astype("float64");bad=(q<.6)|(q>1.6)
d["f"]=np.where(bad,np.log(q),0.);cs=d.groupby("ticker").f.cumsum();tot=d.groupby("ticker").f.transform("sum")
f=np.exp(tot-cs)
for c in P:d[c]=(d[c]*f).astype("float32")
d["high"]=d[P].max(axis=1);d["low"]=d[P].min(axis=1)
pc=d.groupby("ticker").close.shift(1);g=(d.open/pc-1).abs();d=d[~(g>.45)]
d.drop(columns="f").to_parquet(DST)
r=d.groupby("ticker").close.pct_change().abs();print(n0,len(d),"split-fix",bad.sum(),"|r|>.4",(r>.4).sum(),"max",r.max(),"tickers fixed",d.ticker[bad.reindex(d.index)].nunique())
