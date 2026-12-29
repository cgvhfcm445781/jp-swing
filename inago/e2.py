import sys; sys.path.insert(0,'inago')
import numpy as np, pandas as pd
b=pd.read_parquet('data/panel.parquet'); g=b.groupby('Code',sort=False)
for c in['O','H','L','C','AdjO','AdjC','lim','pc','lockU','UL','Va','Vo','AdjFactor','AdjH']: b['n_'+c]=g[c].shift(-1)
b['n2_AdjO']=g.AdjO.shift(-2); b['n_LU']=b.n_pc+b.n_lim
D=b[(b.Date>='2022-01')&(b.Date<'2024-12-25')&(b.C>=100)]
# ---- A: 前日ストップ高 → 翌寄付が前日比+gap以上で空売り(寄付指値)、逆指値+sl、引け買戻し(引け張り付きなら翌寄付)
def A(m,gap,sl=.10,cost=.004,D=D,atlim=True):
    x=D[m(D)&(D.n_O>=D.n_pc*(1+gap))].copy()
    if not atlim: x=x[x.n_O<x.n_LU*0.999]
    e=x.n_O; st=e*(1+sl); hit=(x.n_H>=st)
    ex=np.where(hit,st*1.005,np.where(x.n_lockU==1,x.n2_AdjO/x.n_AdjO*e,x.n_C))
    x['ret']=1-ex/e-cost; return x.dropna(subset=['ret'])
def st(x): 
    r=x.ret*100; return f"n={len(x):5d} win={(r>0).mean()*100:.0f}% avg={r.mean():+.2f} W={r[r>0].mean():+.1f} L={r[r<=0].mean():+.1f} worst={r.min():.1f} days={x.Date.nunique()}"
if __name__=='__main__':
    lk=lambda D:(D.lockU==1)&(D.Va>1e8)
    for gp in(.03,.05,.08,.10,.12,.15,.20): print('A lock gap',gp,'|',st(A(lk,gp)),'| 限度寄り除外',st(A(lk,gp,atlim=False)))
    for sl in(.03,.05,.07,.1,.15,9): print('A gap.1 sl',sl,st(A(lk,.1,sl,atlim=False)))
    x=A(lk,.1,atlim=False); print(x.groupby(x.Mrgn).apply(st)); print(x.groupby(x.MktNm).apply(st)); print(x.groupby(x.Date.dt.year).apply(st))
    print(x.groupby(pd.cut(x.ul5,[0,1,2,3,9])).apply(st)); print(x.groupby(pd.cut(x.C,[0,300,1000,3000,1e6])).apply(st)); print(x.groupby(pd.cut(x.Va,[1e8,5e8,2e9,1e13])).apply(st))
    for nm,m in dict(r5_30=lambda D:(D.r5>.3)&(D.lockU==0)&(D.Va>1e8),r1_10=lambda D:(D.r1>.1)&(D.lockU==0)&(D.Va>1e8),any=lambda D:(D.Va>1e8)&(D.lockU==0),ul5=lambda D:(D.ul5>=1)&(D.lockU==0)&(D.Va>1e8)).items():
        for gp in(.05,.1,.15): print('A',nm,gp,st(A(m,gp,atlim=False)))
    # ---- B: 当日 pc+x*lim に逆指値買い → 引け張り付きなら翌寄付、そうでなければ引け売り
    for liq in(3e7,1e8,5e8):
      for q in(.5,.7,.8,.9,.95):
        x=D[(D.vol_ma20>liq)&(D.pc>=100)].copy(); t=x.pc+q*x.lim; x=x[(x.H>=t)&(x.O<x.pc+x.lim*.999)]; t=t[x.index]
        e=np.maximum(t,x.O)*1.002
        x['ret']=np.where(x.lockU==1,x.n_AdjO/x.AdjC*x.C,x.C)/e-1-.002; x=x.dropna(subset=['ret']); print('B',liq,q,st(x),'lock%',round(x.lockU.mean()*100))
