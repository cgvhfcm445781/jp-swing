import sys; sys.path.insert(0,'inago')
import numpy as np, pandas as pd
b=pd.read_parquet('data/panel.parquet'); g=b.groupby('Code',sort=False)
O1,C1,O2=g.AdjO.shift(-1),g.AdjC.shift(-1),g.AdjO.shift(-2); C3,C5,C10,C20=[g.AdjC.shift(-k) for k in(3,5,10,20)]
b['on']=O1/b.AdjC-1; b['id1']=C1/O1-1; b['on2']=O2/C1-1; b['o3']=C3/O1-1; b['o5']=C5/O1-1; b['o10']=C10/O1-1; b['o20']=C20/O1-1
b=b[(b.Date>='2022-02')&(b.Date<'2024-12-01')&(b.C>=100)&(b.Va>1e8)]
R=['on','id1','on2','o3','o5','o10','o20']
def show(nm,m):
    x=b[m]; print(f"{nm:34s} n={len(x):6d} "+" ".join(f"{r}:{x[r].mean()*100:+.2f}/{(x[r]>0).mean()*100:.0f}%" for r in R))
nl=b.lockU==0
show('all',b.r1>-9)
for lo,hi in[(.05,.08),(.08,.12),(.12,.18),(.18,.5)]: show(f'r1 {lo}-{hi} nolock',nl&(b.r1>lo)&(b.r1<=hi))
show('lockU',b.lockU==1); show('UL touched, not locked',(b.UL==1)&nl)
S=nl&(b.r1>.08)
for q in[(0,.3),(.3,.6),(.6,.9),(.9,1.01)]: show(f'S clv {q}',S&(b.clv>=q[0])&(b.clv<q[1]))
for q in[(0,2),(2,5),(5,15),(15,999)]: show(f'S vr {q}',S&(b.vr>=q[0])&(b.vr<q[1]))
for q in[(-1,0),(0,.2),(.2,.5),(.5,9)]: show(f'S r20 {q}',S&(b.r20>=q[0])&(b.r20<q[1]))
for q in[(1e8,5e8),(5e8,2e9),(2e9,1e10),(1e10,1e13)]: show(f'S Va {q[0]:.0e}',S&(b.Va>=q[0])&(b.Va<q[1]))
for k in(1,2,3,4,5): show(f'streak UP {k} & r5>.2',nl&(b.streak==k)&(b.r5>.2))
show('r5>.5',nl&(b.r5>.5)); show('r5>.5 today down',nl&(b.r5>.5)&(b.r1<0)); show('r5>1',nl&(b.r5>1))
show('ul5>=2 today r1<-.08',(b.ul5>=2)&(b.r1<-.08)); show('ul20>=2 today r1<-.12',(b.ul20>=2)&(b.r1<-.12)); show('ul20>=1 r3<-.25',(b.ul20>=1)&(b.r3<-.25)&(b.LL==0))
show('lock & gap next<2%',(b.lockU==1)&(b.on<.02)); show('lock & gap next>10%',(b.lockU==1)&(b.on>.1))
