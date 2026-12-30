"""探索（2006-2017のみ表示、2018-2021は見ない）: 市場局面 x 銘柄選択 x 出口"""
import sys,json,itertools,numpy as np,pandas as pd,pickle,os
sys.path.insert(0,"research_trend");from engine import *;from feat import *
sec={r["Code"][:4]+".T":r["S33"] for r in json.load(open("data/master.json"))["data"] if r["Code"][4]=="0"}
def load(a,b,f="data/yf_clean.parquet",top=400):
    d=pd.read_parquet(f);d=d[(d.date>=a)&(d.date<=b)]
    n=d.groupby("date").ticker.size();d=d[d.date.isin(n[n>n.median()*.5].index)]
    v=d.sort_values(["ticker","date"]);v["v20"]=v.groupby("ticker").value.transform(lambda x:x.rolling(20,min_periods=15).mean())
    ok=v[(v.v20.groupby(v.date).rank(ascending=False)<=top)&(v.v20>3e8)].ticker.unique();d=d[d.ticker.isin(ok)]
    M=mats(d);F=build(M,sec,top)
    m=F.pop("m");U=F["U"];F={k:x.astype("float32") if k!="U" else x for k,x in F.items()};F["m"]=m;return M,F
def cached(a,b,name,f="data/yf_clean.parquet",top=400):
    fn=f"data/cache_{name}.pkl"
    if os.path.exists(fn):return pickle.load(open(fn,"rb"))
    r=load(a,b,f,top);pickle.dump(r,open(fn,"wb"),protocol=4);return r
def regimes(m):
    return {"any":m.b25>-1,
     "up":(m.b75>.6)&(m.m20>0),
     "thrust":(m.b25min<.15)&(m.b25>.5),
     "thrust2":(m.b25min<.10)&(m.b25>.4),
     "zbt":(m.zmin<.42)&(m.zbt>.58),
     "wash_up":(m.f15max>.15)&(m.m5>.05),
     "deep_dd":(m.mdd.rolling(20).min()<-.2)&(m.m5>.04),
     "dd_thrust":(m.mdd.rolling(20).min()<-.12)&(m.b25min<.15)&(m.b25>.4)}
def picks(F):
    vb=F["vr"]>2
    return {"mom120":(F["d75"]>0,F["r120"]),"rs_lead":(F["hi250"]>-.1,F["r60"]),"newhigh_vol":((F["hi250"]>-.001)&vb,F["vr"]),
     "squeeze_bo":((F["hi60"]>-.001)&(F["bbw"]<.8)&vb,F["vr"]),"theme":((F["SRr20"]>.9)&(F["rk20"]>.7),F["r20"]),
     "theme_lag":((F["SRr20"]>.9)&(F["rk20"]<.5),-F["r20"]),"highvol":(F["d200"]>-9,F["vol60"]),
     "highvol_mom":((F["rkv"]>.7)&(F["r5"]>.05),F["r120"]),"loser":(F["d200"]>-9,-F["d75"]),"loser_turn":((F["d75"]<-.15)&(F["r5"]>.05),F["r5"])}
EX=[dict(sl=s,tp=t,hold=h,trail=tr,limit=0) for s in(.07,.095) for t in(.1,.15,9.) for h in(20,40,60) for tr in(0.,)]
if __name__=="__main__":
    M,F=cached("2005-01-01","2017-12-31","disc");R=regimes(F["m"]);k=sys.argv[1]
    if k=="prep":print(M["close"].shape);sys.exit()
    R={x:R[x] for x in k.split(",")};P=picks(F);rows=[]
    for (rn,rg),(pn,(mk,sc)) in itertools.product(R.items(),P.items()):
        s=pick(F,mk,sc,3,days=rg.fillna(False).values)
        s=s[s.ti>=250]
        if len(s)==0:continue
        for e in EX:
            q=run(M,s,**e);rows.append(dict(reg=rn,pick=pn,**e,**st(q),yrs=q.date.dt.year.nunique() if len(q) else 0))
    X=pd.DataFrame(rows);X.to_csv("data/explore1_"+k.replace(",","_")+".csv",index=False);pd.set_option("display.width",220)
