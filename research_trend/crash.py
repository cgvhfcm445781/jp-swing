"""底打ち初動: 局面トリガー × 銘柄選択 × 出口。1回=同じ日に買う k 銘柄のバスケット。同一局面の再購入は gap 営業日空ける"""
import itertools;from explore1 import *
def trig(m):
    out={}
    for f in(.10,.20,.30):
        for up in(.015,.025):
            out[f"f{f}_u{up}"]=(m.f15max>f)&(m.m1>up)
    for b in(.05,.10):
        for a in(.7,.8):out[f"b{b}_a{a}"]=(m.b25min.rolling(5).min()<b)&(m.adv>a)&(m.m1>.01)
    out["ddthr"]=(m.mdd.rolling(20).min()<-.15)&(m.b25min<.10)&(m.b25>.3)
    out["zbt"]=(m.zmin<.40)&(m.zbt>.55)&(m.mdd<-.08)
    return {k:v.fillna(False).values for k,v in out.items()}
def sel(F):
    big=F["val20"].rank(axis=1,ascending=False)<=200
    return {"d25":(F["d200"]>-9,-F["d25"]),"d75":(F["d200"]>-9,-F["d75"]),"d75big":(big,-F["d75"]),"beta":(F["d200"]>-9,F["vol60"]),"betabig":(big,F["vol60"]),
     "themelead":((F["SRr5"]>.85),F["r5"]),"themedeep":((F["SRr5"]>.7),-F["d75"]),"rs":(F["rk120"]>.8,-F["d25"]),"rsbig":((F["rk120"]>.7)&big,F["r120"]),"fall60":(F["d200"]>-9,-F["r60"])}
def first(d,gap,start=250):
    o=[];l=-999
    for t in np.where(d)[0]:
        if t>=start and t-l>=gap:o.append(t);l=t
    a=np.zeros(len(d),bool);a[o]=True;return a
def basket(M,F,days,mk,sc,k,**e):
    s=pick(F,mk,sc,k,days=days)
    if len(s)==0:return s,None
    q=run(M,s,dedupe=False,**e);b=q.groupby("ti").agg(ret=("ret","mean"),nn=("ret","size"),date=("date","first"),xi=("xi","max"),wi=("ret","min")).reset_index();return q,b
if __name__=="__main__":
    M,F=cached("2005-01-01","2017-12-31","disc");rows=[];T=trig(F["m"]);S=sel(F);w=int(sys.argv[1]);T=dict(list(T.items())[w::4])
    for (tn,d),gap in itertools.product(T.items(),(10,)):
        dd=first(d,gap)
        for (sn,(mk,sc)),k in itertools.product(S.items(),(5,10)):
            for sl,tp,h in itertools.product((.095,),(.08,.12,.2,9.),(10,20,40,60)):
                q,b=basket(M,F,dd,mk,sc,k,sl=sl,tp=tp,hold=h,limit=1)
                if b is None or len(b)<8:continue
                rows.append(dict(t=tn,s=sn,k=k,tp=tp,h=h,nb=len(b),yrs=b.date.dt.year.nunique(),bwin=(b.ret>0).mean(),bmean=b.ret.mean(),bworst=b.ret.min(),n=len(q),win=(q.ret>0).mean(),worst=q.ret.min(),o10=(q.ret<-.105).mean()))
    X=pd.DataFrame(rows);X.to_csv(f"data/crash_{w}.csv",index=False);pd.set_option("display.width",220)
