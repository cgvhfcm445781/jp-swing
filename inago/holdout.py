import sys; sys.path.insert(0,'inago')
import pickle, numpy as np, pandas as pd
from sim import S, stat
from scan import EX, pool
res=pickle.load(open('data/scan0.pkl','rb')); print('合格した条件',len(res)); s=S(lo='2025-01',hi='2026-12-29'); b=s.b; pm=pool(s)
out=[]; ys={}
for nm in EX: 
    t=s.run(pm,**EX[nm]); r=np.full(len(b),np.nan); r[t.i.values]=t.ret.values; ys[nm]=r
for nm,c,n,D,w,a,*_ in res:
    m=pm&(s.dt>=np.datetime64('2025-01-01'))
    for f,op,v in c: m=m&((b[f].values>v) if op=='>' else (b[f].values<v))
    r=ys[nm][m]; d=b.Date.values[m]; k=~np.isnan(r); q=pd.DataFrame(dict(d=d[k],r=r[k])); 
    if len(q)<10: continue
    g=q.assign(w=q.r>0).groupby('d')[['r','w']].mean(); out.append((nm,str(c),int(n),w,a,len(q),len(g),g.w.mean(),g.r.mean(),(q.r>0).mean(),q.r.mean()))
o=pd.DataFrame(out,columns='exit cond n_in win_in avg_in n_out days win avg twin tavg'.split())
print(o.groupby('exit')[['win_in','avg_in','win','avg']].agg('mean').round(3).assign(n=o.groupby('exit').size()))
print('未使用期間でも日平均勝率70%以上かつ平均+3%以上:',((o.win>=.7)&(o.avg>=.03)&(o.twin>=.7)&(o.days>=20)).sum(),'/',len(o),' 期待値プラス:',(o.avg>0).mean().round(2))
print(o[o.days>=20].sort_values('win',ascending=False).head(12).round(3).to_string())
