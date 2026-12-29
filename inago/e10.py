import sys; sys.path.insert(0,'inago')
import numpy as np, pandas as pd
from sim import S, stat
from scan import pool
T=np.array([100,200,500,700,1000,1500,2000,3000,5000,7000,10000,15000,20000,30000,50000,70000,100000,150000]); W=np.array([30,50,80,100,150,300,400,500,700,1000,1500,3000,4000,5000,7000,10000,15000,30000])
y=S(lo='2005-06',hi='2021-12-31',path='data/ypanel.parquet'); b=y.b
lim=W[np.searchsorted(T,b.pc.fillna(1e5).values,side='right').clip(0,17)]; g=lambda s:s.groupby(b.Code,sort=False)
q=b.H-b.pc-lim; b['UL']=((q.abs()<=np.maximum(lim*.01,.5))&(lim>0)&(b.H>b.pc)).astype('int8')      # 値幅上限にちょうど到達
b['ul5']=g(b.UL).transform(lambda x:x.rolling(5,min_periods=1).sum()); b['ul20']=g(b.UL).transform(lambda x:x.rolling(20,min_periods=1).sum())
b['jp']=g((b.r1.abs()>.45).astype(int)).transform(lambda x:x.rolling(61,min_periods=1).max()); b['mgn']=1; b['Mrgn']=1
A=S(hi='2024-12-31'); B=S(lo='2025-01',hi='2026-12-29')
V={'候補: r20<-.1,ul5>=1,mx20<.1':lambda b:(b.r20<-.1)&(b.ul5>=1)&(b.mx20<.1),'周辺 mx20<.12':lambda b:(b.r20<-.1)&(b.ul5>=1)&(b.mx20<.12),'周辺 mx20<.15':lambda b:(b.r20<-.1)&(b.ul5>=1)&(b.mx20<.15),'周辺 r20<-.05':lambda b:(b.r20<-.05)&(b.ul5>=1)&(b.mx20<.1),'周辺 r20<-.15':lambda b:(b.r20<-.15)&(b.ul5>=1)&(b.mx20<.1),'周辺 ul20':lambda b:(b.r20<-.1)&(b.ul20>=1)&(b.mx20<.1),
 'r20<-.25,br<.35,sd<.03':lambda b:(b.r20<-.25)&(b.mk_br<.35)&(b.sd20<.03),'r5<-.2,sd<.03':lambda b:(b.r5<-.2)&(b.sd20<.03)&(b.vol_ma20>5e8)}
for n,f in V.items():
    for lab,s in(('探索22-24',A),('未使用25-26',B),('別データ05-21',y)):
        m=pool(s)&f(s.b).values&((s.b.jp==0).values if s is y else True)
        t=s.run(m,ctp=.03,hold=10); print(f'{n:30s}{lab:12s}',stat(t))
