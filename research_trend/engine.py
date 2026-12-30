"""トレンド先回り戦略の検証エンジン（既存 live2.py とは独立）
約定: シグナル日の翌営業日寄付 / 逆指値は窓開けなら寄付値 / 利確は終値判定→翌寄付 or 指値 / コスト0.2%"""
import numpy as np, pandas as pd
from numba import njit
COST=0.002
def mats(df):
    df=df.drop_duplicates(["ticker","date"])
    return {c:df.pivot(index="date",columns="ticker",values=c) for c in ["open","high","low","close","value"]}
@njit(cache=True)
def sim(O,H,L,C,ti,si,sl,tp,trail,hold,limit):
    """sl:損切り幅 tp:利確幅 trail:最高終値からの下落率(0=なし) hold:最大日数 limit:1=指値利確 0=終値判定翌寄付"""
    n=len(ti);R=np.full(n,np.nan);X=np.full(n,-1);T=O.shape[0]
    for k in range(n):
        s=si[k];e=ti[k]+1
        if e>=T or not O[e,s]>0: continue
        ep=O[e,s];stop=ep*(1-sl);hi=ep;last=ep;done=False
        for j in range(e,min(e+hold,T)):
            if not O[j,s]>0: continue           # 売買不成立日
            if j>e and O[j,s]<=stop: R[k]=O[j,s]/ep-1;X[k]=j;done=True;break
            if limit and j>e and O[j,s]>=ep*(1+tp): R[k]=O[j,s]/ep-1;X[k]=j;done=True;break
            if L[j,s]<=stop: R[k]=stop/ep-1;X[k]=j;done=True;break      # 同日に両方到達なら損切り優先
            if limit and H[j,s]>=ep*(1+tp): R[k]=tp;X[k]=j;done=True;break
            last=C[j,s]
            hi=max(hi,last)
            if (not limit) and last>=ep*(1+tp) or j==e+hold-1:
                q=j+1
                while q<T and not O[q,s]>0: q+=1
                if q<T: R[k]=O[q,s]/ep-1;X[k]=q;done=True
                break
            if trail>0: stop=max(stop,hi*(1-trail))
        if not done and X[k]<0:
            # データ末尾: 上場廃止なら最終値で清算、期間末なら未確定(NaN)
            if e+hold<T: R[k]=last/ep-1;X[k]=min(e+hold,T-1)
    return R-COST,X
def run(M,sig,sl=.1,tp=9.,trail=0.,hold=20,limit=0,dedupe=True):
    """sig: DataFrame(ti,si) 日付順。保有中銘柄の再購入は禁止"""
    if "_a" not in M:M["_a"]=[M[c].values.astype(float) for c in ["open","high","low","close"]]
    a=M["_a"]
    ti=sig.ti.values.astype(np.int64);si=sig.si.values.astype(np.int64)
    r,x=sim(*a,ti,si,sl,tp,trail,hold,limit)
    s=sig.assign(ret=r,xi=x).dropna(subset=["ret"])
    if dedupe and len(s):
        last={};keep=[]
        for t,c,xx in zip(s.ti.values,s.si.values,s.xi.values):
            ok=last.get(c,-1)<=t;keep.append(ok)
            if ok:last[c]=xx
        s=s[np.array(keep)]
    return s.assign(date=M["close"].index[s.ti.values],ticker=M["close"].columns[s.si.values])
def st(s):
    if len(s)==0:return dict(n=0)
    r=s.ret;m=s.date.dt.to_period("M").nunique()
    return dict(n=len(s),mon=m,win=(r>0).mean(),mean=r.mean(),worst=r.min(),over10=(r<-.105).mean())
