"""主役銘柄の投げ売り後反転: 周辺パラメータの頑健性（〜2017のみ）"""
from crash import *
M,F=cached("2005-01-01","2017-12-31","disc");m=F["m"];w=int(sys.argv[1]);rows=[]
F["rk250"]=F["r250"].where(F["U"]).rank(axis=1,pct=True)
T={(b,a):((m.b25min.rolling(5).min()<b)&(m.adv>a)&(m.m1>.01)).fillna(False).values for b in(.05,.075,.10,.15) for a in(.75,.80,.85,.90)}
for (b,a),d in list(T.items())[w::4]:
    dd=first(d,10)
    for lk,th,(rn,sc),k in itertools.product(("rk60","rk120","rk250"),(.7,.8,.9),(("d25",-F["d25"]),("r5",-F["r5"]),("vol",F["vol60"])),(5,10)):
        s=pick(F,F[lk]>th,sc,k,days=dd)
        for sl,tp,h in itertools.product((.07,.095),(.12,.2),(20,40)):
            q=run(M,s,dedupe=False,sl=sl,tp=tp,hold=h,limit=1);g=q.groupby("ti").ret.mean()
            rows.append(dict(b=b,a=a,lk=lk,th=th,rank=rn,k=k,sl=sl,tp=tp,h=h,nb=len(g),bwin=(g>0).mean(),bmean=g.mean(),bworst=g.min(),win=(q.ret>0).mean(),o10=(q.ret<-.105).mean()))
pd.DataFrame(rows).to_csv(f"data/rsg_{w}.csv",index=False)
