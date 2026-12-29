import sys; sys.path.insert(0,'inago')
import numpy as np, pandas as pd, lightgbm as lgb, time
from sim import S, stat
which=sys.argv[1]; s=S(); b=s.b
F=['r1','r2','r3','r5','r10','r20','r60','vr','vr60','sd20','hh20','hh60','hh250','d5','d25','d75','clv','gap','body','rng','ul5','ul20','mx20','streak','age','mk_r1','mk_br','mk_d25','nul','lC','lV','lockU','mg','gr']
b['lC']=np.log(b.C); b['lV']=np.log(b.vol_ma20+1); b['mg']=pd.to_numeric(b.Mrgn,errors='coerce'); b['gr']=b.MktNm.isin(['グロース','マザーズ','JASDAQ グロース']).astype(int)
base=(b.C>=100)&(b.vol_ma20>3e7)&(b.Va>5e7)
C={'先回り(静かな株→20%高)':(base&(b.r5<.08)&(b.ul20==0),dict(tp=.2,sl=.1,hold=10)),
   '継続(急騰後買い)':(base&((b.r1>.05)|(b.ul5>=1)|(b.r5>.15)),dict(tp=.15,sl=.1,hold=5)),
   '空売り(急騰後)':(base&((b.r1>.08)|(b.ul5>=1)|(b.r5>.2)),dict(side=-1,tp=.15,sl=.1,hold=5)),
   '持ち越し(引け買い翌寄付売り)':(base&((b.r1.abs()>.04)|(b.vr>3)),dict(entry=1,sl=.1,hold=1,ctp=-9.))}
nm=list(C)[int(which)]; m,kw=C[nm]; t=s.run(m,**kw); t=t.set_index('i').join(b[F+['Code']]).sort_values('Date')
if len(t)>450000: t=t.sample(450000,random_state=0).sort_values('Date')
out=[]
for q in pd.period_range('2023Q1','2024Q4',freq='Q'):
    a=q.start_time; tr=t[t.Date<a-pd.Timedelta(days=35)]; te=t[(t.Date>=a)&(t.Date<=q.end_time)]
    pr=0
    for sd in (0,1): 
        M=lgb.train(dict(objective='regression',learning_rate=.03,num_leaves=15,min_data_in_leaf=300,feature_fraction=.5,bagging_fraction=.7,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=1,seed=sd),lgb.Dataset(tr[F],tr.ret.clip(-.12,.2)),200); pr=pr+M.predict(te[F])
    trp=M.predict(tr[F]); te=te.assign(p=pr/2); out.append(te)
o=pd.concat(out); print(f'== {nm} 全体',stat(o),'日内順位相関',round(o.groupby('Date')[['p','ret']].apply(lambda x:x.p.rank().corr(x.ret.rank()) if len(x)>5 else np.nan).mean(),3))
o['rk']=o.groupby('Date').p.rank(ascending=False,method='first')
for k in(1,3,5): print(f'  毎日上位{k}',stat(o[o.rk<=k]))
for qu in(.99,.997,.999): print(f'  予測上位{(1-qu)*100:.1f}%',stat(o[o.p>=o.p.quantile(qu)]))
for y,x in o[o.rk<=1].groupby(o.Date.dt.year): print('   ',y,'top1',stat(x))
