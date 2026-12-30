"""主役銘柄の投げ売り後反転の判定。シグナル定義は探索期間で固定(b=.05,a=.80,rk120>.8,25日乖離が深い順)。出口・kは全部並べて表示"""
from crash import *
def ev(M,F,per):
    m=F["m"];d=((m.b25min.rolling(5).min()<.05)&(m.adv>.80)&(m.m1>.01)).fillna(False).values;dd=first(d,10);o=[]
    for k,sl,tp,h in itertools.product((5,10),(.07,.095),(.08,.12,.2),(20,40)):
        q=run(M,pick(F,F["rk120"]>.8,-F["d25"],k,days=dd),dedupe=False,sl=sl,tp=tp,hold=h,limit=1);q=q.assign(p="-")
        for a,b in per:
            z=q[(q.date>=a)&(q.date<b)];g=z.groupby("date").ret.mean();o.append(dict(p=a+"-",k=k,sl=sl,tp=tp,h=h,nb=len(g),bwin=(g>0).mean(),bmean=g.mean(),bworst=g.min(),n=len(z),win=(z.ret>0).mean(),worst=z.ret.min()))
    g=q.groupby("date").ret.agg(["mean","min","size"]);return pd.DataFrame(o),g
if __name__=="__main__":
    M,F=cached("2017-01-01","2026-12-29","post");X,g=ev(M,F,(("2018","2022"),("2022","2027")));pd.set_option("display.width",200)
    print(X.groupby("p")[["nb","bwin","bmean","bworst","win","worst"]].mean().round(3));print(X.round(3).to_string());print(g.round(3).to_string())
