"""特徴量（すべてシグナル日の終値までの情報のみ）"""
import numpy as np, pandas as pd
def build(M,sec,top=400,minval=3e8):
    C=M["close"];H=M["high"];L=M["low"];O=M["open"];V=M["value"];F={}
    Cf=C.ffill(limit=5);r1=Cf.pct_change(fill_method=None)
    F["r1"]=r1
    for n in (5,20,60,120,250):F[f"r{n}"]=Cf/Cf.shift(n)-1
    for n in (25,75,200):F[f"d{n}"]=Cf/Cf.rolling(n,min_periods=int(n*.8)).mean()-1
    F["hi250"]=Cf/Cf.rolling(250,min_periods=200).max()-1
    F["hi60"]=Cf/Cf.rolling(60,min_periods=50).max()-1
    F["vol20"]=r1.rolling(20,min_periods=15).std();F["vol60"]=r1.rolling(60,min_periods=45).std()
    F["val20"]=V.rolling(20,min_periods=15).mean();F["vr"]=V/F["val20"].shift(1);F["vr5"]=V.rolling(5).mean()/V.rolling(60,min_periods=45).mean()
    F["bbw"]=F["vol20"]/F["vol60"]
    F["clv"]=(C-L)/(H-L).replace(0,np.nan)
    rk=F["val20"].rank(axis=1,ascending=False);U=(rk<=top)&(F["val20"]>minval)&(C>50)&(r1.abs()<.4)
    F["U"]=U
    pr=lambda X:X.where(U).rank(axis=1,pct=True)
    F["rk20"]=pr(F["r20"]);F["rk60"]=pr(F["r60"]);F["rk120"]=pr(F["r120"]);F["rkv"]=pr(F["vol60"])
    # 市場
    m=pd.DataFrame(index=C.index);ew=r1.where(U).mean(axis=1)
    m["mkt"]=(1+ew.fillna(0)).cumprod();m["m1"]=ew
    for n in (5,20,60):m[f"m{n}"]=m.mkt/m.mkt.shift(n)-1
    m["mdd"]=m.mkt/m.mkt.rolling(250,min_periods=60).max()-1
    n=U.sum(axis=1)
    m["b25"]=((F["d25"]>0)&U).sum(axis=1)/n;m["b75"]=((F["d75"]>0)&U).sum(axis=1)/n;m["b200"]=((F["d200"]>0)&U).sum(axis=1)/n
    m["f15"]=((F["d25"]<-.15)&U).sum(axis=1)/n
    m["adv"]=((r1>0)&U).sum(axis=1)/((r1!=0)&U).sum(axis=1);m["zbt"]=m.adv.ewm(span=10).mean();m["zmin"]=m.zbt.rolling(10).min()
    m["b25min"]=m.b25.rolling(15).min();m["f15max"]=m.f15.rolling(10).max();m["mv"]=ew.rolling(20).std()
    m["nh"]=((F["hi250"]>=-1e-9)&U).sum(axis=1)/n
    F["m"]=m
    # 業種(テーマ)モメンタム
    s=pd.Series(sec).reindex(C.columns);
    for k in ("r5","r20","r60","r1"):
        G=F[k].where(U).T.groupby(s).mean().T;F["S"+k]=G.reindex(columns=s.values).set_axis(C.columns,axis=1);
        if k!="r1":F["SR"+k]=G.rank(axis=1,pct=True).reindex(columns=s.values).set_axis(C.columns,axis=1)
    return F
def pick(F,mask,score,k,asc=False,days=None):
    """日ごとに条件を満たす銘柄を score 上位k件（シグナル日の行だけ処理）"""
    d=np.arange(len(score)) if days is None else np.where(days)[0]
    X=score.values[d].astype(float);X=-X if asc else X
    X=np.where(mask.values[d]&F["U"].values[d]&np.isfinite(X),X,-np.inf);out=[]
    for i,t in enumerate(d):
        o=np.argsort(-X[i],kind="stable")[:k];out+=[(t,c) for c in o if X[i,c]>-np.inf]
    return pd.DataFrame(out,columns=["ti","si"])
