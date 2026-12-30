"""カップウィズハンドル検出と特徴量。python inago/cup.py y|j → data/cup_{y,j}.parquet"""
import sys; sys.path.insert(0,'inago')
import numpy as np, pandas as pd
from numba import njit, prange
from sim import S
@njit(parallel=True)
def detect(code,O,H,L,C,V,start):
    N=len(C); out=np.full((N,12),np.nan)
    for i in prange(N):
        s=start[i]
        if i-s<200 or not (C[i]>C[i-1]) : continue
        # 左縁: 30〜160日前の最高値
        a=i-160; l=a
        for j in range(a,i-29):
            if H[j]>H[l]: l=j
        if l<=a: continue
        # 底
        bt=l+1
        for j in range(l+1,i-5):
            if L[j]<L[bt]: bt=j
        if bt-l<7 or i-bt<10: continue
        # 右縁 = 底の後の最高値(前日まで)
        r=bt+3
        for j in range(bt+3,i):
            if H[j]>=H[r]: r=j
        hl=i-r
        if hl<3 or hl>30 or not(C[i]>H[r]): continue
        dep=1-L[bt]/H[l]; rr=H[r]/H[l]
        if dep<.10 or dep>.55 or rr<.80 or rr>1.10: continue
        m=L[r+1]; vh=0.; 
        for j in range(r+1,i): m=min(m,L[j]); vh+=V[j]
        vh/=(i-r-1) if i-r-1>0 else 1
        hd=1-m/H[r]
        if hd<.02 or hd>.20 or m<L[bt]+.4*(H[r]-L[bt]): continue
        vc=0.
        for j in range(l,r+1): vc+=V[j]
        vc/=(r-l+1); p=L[l]
        for j in range(max(s,l-120),l): p=min(p,L[j])
        # なめらかさ: 底付近(下1/3)にいた日数の割合
        z=0; th=L[bt]+(H[l]-L[bt])/3
        for j in range(l,r+1): z+=C[j]<th
        vb=0.
        for j in range(max(l,bt-5),bt+6): vb+=V[j]
        out[i]=np.array([dep,rr,r-l,hl,hd,vh/max(vc,1),H[l]/p-1,z/(r-l+1),vb/11/max(vc,1),C[i]/H[r]-1,V[i]/max(vh,1),(bt-l)/(r-l)])
    return out
CF=['depth','rim','cuplen','hlen','hdep','hvol','prior','ubase','bvol','brk','bkvol','sym']
MF=['r1','r5','r20','r60','r120','vr','sd20','hh250','d25','d75','clv','gap','body','mk_r1','mk_br','mk_d25','mk60','rs60','rs120','lV','lC','mx60','upvol','sec60']
EX={f'tp{int(tp*100)}_sl{int(sl*100)}_h{h}':dict(tp=tp,sl=sl,hold=h) for tp in(.1,.15,.2,.3,.5) for sl in(.07,.1) for h in(20,60,120)}
def build(w):
    s=S(lo='2006-01',hi='2021-12-31',path='data/ypanel.parquet') if w=='y' else S(lo='2022-09',hi='2026-12-29'); b=s.b
    g=lambda x:x.groupby(b.Code,sort=False); start=pd.Series(np.arange(len(b))).groupby(s.code).transform('min').values
    V=b.Va.fillna(0).values.astype(float); o=detect(s.code,*s.p,V,start); ok=~np.isnan(o[:,0])
    b['v20']=g(b.Va).transform(lambda x:x.rolling(20,min_periods=10).mean()); liq=(b.v20>5e7)&(b.C>=100)&(b.lockU==0)&(b.Date>=s.lo)
    b['r120']=b.AdjC/g(b.AdjC).shift(120)-1; b['mx60']=g(b.r1).transform(lambda x:x.rolling(60,min_periods=5).max())
    b['upvol']=g(b.Va.where(b.r1>0,0)).transform(lambda x:x.rolling(50).sum())/g(b.Va).transform(lambda x:x.rolling(50).sum())
    q=b[b.v20>5e7]; b['rs60']=q.groupby('Date').r60.rank(pct=True); b['rs120']=q.groupby('Date').r120.rank(pct=True)
    b['mk60']=b.Date.map(q.groupby('Date').r60.median()); b['lV']=np.log(b.v20); b['lC']=np.log(b.C.clip(1))
    b['sec60']=b.groupby(['Date','S33']).r60.transform('median')-b.mk60 if w=='j' else np.nan
    if w=='y': liq&=g(b.r1).transform(lambda x:(x.abs()>.45).astype(int).rolling(250,min_periods=1).max())==0
    m=(ok&liq.values); idx=np.flatnonzero(m); keep=[]; last=(-1,-99)     # 同一銘柄は10日以内の再シグナルを除く
    for i in idx:
        if s.code[i]==last[0] and i-last[1]<10: continue
        keep.append(i); last=(s.code[i],i)
    m=np.zeros(len(b),bool); m[keep]=True
    d=b.loc[m,['Date','Code']+MF].copy(); d[CF]=o[m]
    for n,k in EX.items(): d[n]=s.run(m,**k).set_index('i').ret; 
    D=np.sort(b.Date.unique()); d['left']=len(D)-1-np.searchsorted(D,d.Date.values)
    for h in(20,60,120):                                                   # 保有期間が終わっていないものは除く
        for n in EX:
            if n.endswith(f'_h{h}'): d.loc[d.left<h+2,n]=np.nan
    # 比較用: 同じ日の全候補の平均
    al=liq.values&b.Date.isin(d.Date.unique()).values&(np.arange(len(b))%5==0)
    for n in('tp20_sl10_h60','tp50_sl10_h120'): t=s.run(al,**EX[n]); d['mkt_'+n]=d.Date.map(t.groupby('Date').ret.mean())
    d.to_parquet(f'data/cup_{w}.parquet'); print(w,d.shape,d.Date.min(),d.Date.max(),d.groupby(d.Date.dt.year).size().to_dict())
if __name__=='__main__': build(sys.argv[1])
