from basket import *
import sys
from concurrent.futures import ProcessPoolExecutor
y=None if 'e8' in sys.argv[0] or 'e9' in sys.argv[0] else P('data/ypanel.parquet','2005-06-01','2021-12-31')
B=dict(th=.05,mx=.12,d25=-.15,K=10,tp=.10,sl=.08,hold=20,nsl=.10,ntp=.20,liq=2e8,cost=.004,key='mx60')
def go(d,p=None):
    p=p or y; q={**B,**d}
    return run2(p,lambda M:M.mk_br<q['th'],lambda x:(x.mx60>q['mx'])&(x.d25<q['d25']),q['key'],q['K'],q['tp'],q['sl'],q['hold'],q['cost'],q['liq'],False,q['nsl'],q['ntp'],1)
V=[{}]+[{'th':v} for v in(.03,.04,.06,.07,.08)]+[{'mx':v} for v in(0,.08,.15,.2)]+[{'d25':v} for v in(-.05,-.1,-.2,-.25)]+[{'K':v} for v in(5,7,15,20,30)]+[{'tp':v} for v in(.06,.08,.12,.15,.2)]+[{'sl':v} for v in(.05,.06,.1,9)]+[{'hold':v} for v in(10,15,30)]+[{'nsl':v} for v in(.07,.08,.12)]+[{'ntp':v} for v in(.12,.15,.25,.3)]+[{'liq':v} for v in(5e7,1e8,5e8,1e9)]+[{'cost':v} for v in(.008,.012)]
def f(d):
    r=go(d); a=r[r.Date<'2013']; b=r[r.Date>='2013']; tr=np.concatenate(r.tr.values)
    return f"{str(d):16s} {st(r)} | 〜2012 {len(a)}回 {(a.ret>0).mean()*100:.0f}% {a.ret.mean()*100:+.1f} | 2013〜 {len(b)}回 {(b.ret>0).mean()*100:.0f}% {b.ret.mean()*100:+.1f} | 個別銘柄勝率{(tr>0).mean()*100:.0f}%"
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for l in ex.map(f,V): print(l)
    r=go({}); print(r[['Date','h','ret','mn','n']].round(3).to_string())
