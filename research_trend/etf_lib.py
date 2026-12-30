import sys,numpy as np,pandas as pd,pickle
sys.path.insert(0,"research_trend");from engine import *
def clean(d):
    """分割調整漏れの補正: 1日で0.6倍未満/1.7倍超の段差は分割とみなし過去側を連結。open=0等の欠損は終値で補う"""
    out=[]
    for t,g in d.sort_values(["ticker","date"]).groupby("ticker"):
        g=g.copy();c=g.close.values;r=np.ones(len(g));q=c[1:]/c[:-1];bad=(q<.6)|(q>1.7);r[1:][bad]=q[bad]
        f=np.cumprod(r[::-1])[::-1];f=np.append(f[1:],1.)
        for k in("open","high","low","close"):g[k]=g[k]*f
        for k in("open","high","low"):
            x=g[k];b=~(x>0)|((x/g.close-1).abs()>.25);g.loc[b,k]=g.close[b]
        g["high"]=g[["open","high","low","close"]].max(axis=1);g["low"]=g[["open","high","low","close"]].min(axis=1);out.append(g)
    return pd.concat(out)
def efeat(M):
    """各銘柄それぞれの取引日ベースで計算（国ごとの休日ずれ対策）"""
    C=M["close"];F={k:{} for k in["r20","r60","r120","r250","d50","d200","s200","hi250","dd60","v20","v60","v250","age"]}
    for t in C:
        c=C[t].dropna();l=np.log(c).diff();F["age"][t]=pd.Series(np.arange(len(c)),c.index)
        for n in(20,60,120,250):F[f"r{n}"][t]=c/c.shift(n)-1
        m=c.rolling(200).mean();F["d50"][t]=c/c.rolling(50).mean()-1;F["d200"][t]=c/m-1;F["s200"][t]=m/m.shift(20)-1
        F["hi250"][t]=c/c.rolling(250).max()-1;F["dd60"][t]=(c/c.rolling(250).max()-1).rolling(60).min()
        for n in(20,60,250):F[f"v{n}"][t]=l.rolling(n).std()*250**.5
    return {k:pd.DataFrame(v).reindex(index=C.index,columns=C.columns) for k,v in F.items()}
def sigs(mask,step=5):
    a=mask.values.copy();a[np.arange(len(a))%step!=0]=False
    t,s=np.where(a);return pd.DataFrame({"ti":t,"si":s})
