from basket import *
from concurrent.futures import ProcessPoolExecutor
y=P('data/ypanel.parquet','2005-06-01','2021-12-31')
G=[(t,sn,n,nt,tp,sl,h,dy) for t in('br<.05','br<.10') for sn in('元急騰','高ボラ') for n,nt in((.10,9.),(.10,.2),(.15,9.),(9.,9.)) for tp,sl,h in((.10,.08,20),(.08,.06,20)) for dy in(1,3)]
def f(g):
    t,sn,n,nt,tp,sl,h,dy=g; fl,k,a=SEL[sn]; r=run2(y,TR[t],fl,k,10,tp,sl,h,asc=a,nsl=n,ntp=nt,days=dy); return f"{t} {sn:5s} 個別SL{n} 個別TP{nt} かごtp{tp} sl{sl} 分割{dy} "+st(r)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for l in ex.map(f,G): print(l)
    r=y.run(TR['br<.05'],*SEL['元急騰'][:2],10,.10,.08,20); print(r[['Date','h','ret','n','iw','mn']].round(3).to_string())
