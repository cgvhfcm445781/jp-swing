import sys; sys.path.insert(0,'inago')
import numpy as np, pandas as pd, itertools
from sim import S
def epi(t,gap=15):
    d=np.sort(t.Date.unique()); e=np.r_[0,np.cumsum(np.diff(d)>np.timedelta64(gap,'D'))]; return t.Date.map(dict(zip(d,e)))
def st2(t):
    if len(t)<5: return f"n={len(t)}"
    t=t.assign(e=epi(t)); r=t.ret*100; E=t.groupby('e').ret.mean()
    return f"n={len(t):4d} 日={t.Date.nunique():3d} 局面={len(E):3d} 勝率={(r>0).mean()*100:3.0f}% 平均={r.mean():+5.1f} W={r[r>0].mean():+5.1f} L={r[r<=0].mean():+5.1f} 最悪={r.min():6.1f} <-10.5%={(r<-10.5).mean()*100:3.1f}% | 局面勝率={(E>0).mean()*100:3.0f}% 局面平均={E.mean()*100:+.1f}"
def pick(b,m,key,k,asc=True):
    x=b.loc[m,['Date',key]].sort_values(['Date',key],ascending=[True,asc]); i=x.groupby('Date').head(k).index; o=np.zeros(len(b),bool); o[i]=True; return o
if __name__=='__main__':
    s=S(lo='2005-06',hi='2021-12-31',path='data/ypanel.parquet'); b=s.b
    base=(b.vol_ma20>2e8)&(b.C>=50)&(b.jump==0)&(b.age>60)
    env={'br<.1':b.mk_br<.1,'br<.1反発日':(b.mk_br<.1)&(b.mk_r1>.01),'br<.05':b.mk_br<.05,'mk_d25<-.1':b.mk_d25<-.10,'mk_d25<-.1反発':(b.mk_d25<-.10)&(b.mk_r1>.01),'mk_r1<-.04':b.mk_r1<-.04,'mk_d25<-.07&br<.1':(b.mk_d25<-.07)&(b.mk_br<.1)}
    for en,e in env.items():
        for sn,key,extra,asc in [('全体','d25',True,None),('下落率大','r5',b.r5<-.15,True),('乖離深','d25',b.d25<-.2,True),('当日急落','r1',b.r1<-.12,True),('元急騰(mx60)','mx60',(b.mx60>.12)&(b.d25<-.15),False),('高ボラ','sd20',b.d25<-.15,False)]:
            m=(base&e&extra).values
            if asc is not None: m=pick(b,m,key,5,asc)
            for x in (dict(hold=10),dict(tp=.2,hold=20)):
                t=s.run(m,**x); print(f"{en:14s}{sn:10s}{'h10' if x['hold']==10 else 'tp20h20':8s}",st2(t))
