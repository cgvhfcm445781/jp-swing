import sys;sys.path.insert(0,"research_trend")
from crash import *
g=sys.argv[1];fn=f"data/st_{g}.pkl"
f={"JPYF":"data/yf_clean.parquet","JP0":"data/wc_JP0.parquet","JQ":"data/jq_all.parquet"}[g]
d=pd.read_parquet(f);n=d.groupby("date").ticker.size();d=d[d.date.isin(n[(n>=60)&(n>n.rolling(250,min_periods=1).median()*.5)].index)]
v=d.groupby("ticker").value.transform(lambda x:x.rolling(20,min_periods=15).mean());rk=v.groupby(d.date).rank(ascending=False);d=d[d.ticker.isin(d.ticker[(rk<=600)&(v>3e8)].unique())]
M=mats(d);rows=[];BASE=dict(b=.05,a=.80,up=.01,lk="rk120",th=.8,k=10,sl=.095,tp=.12,h=20,gap=10,delay=0,top=400,cost=0.)
FF={}
def go(tag,**kw):
    c={**BASE,**kw}
    if c["top"] not in FF:FF[c["top"]]=build(M,sec,c["top"],3e8)
    F=FF[c["top"]];m=F["m"];dd=first(((m.b25min.rolling(5).min()<c["b"])&(m.adv>c["a"])&(m.m1>c["up"])).fillna(False).values,c["gap"])
    if not dd.any():return
    s=pick(F,F[c["lk"]]>c["th"],-F["d25"],c["k"],days=dd);s["ti"]+=c["delay"]
    q=run(M,s,dedupe=False,sl=c["sl"],tp=c["tp"],hold=c["h"],limit=1);q["ret"]-=c["cost"]
    for t,z in q.groupby("ti"):rows.append((tag,g,z.date.iloc[0],z.ret.mean(),z.ret.min(),(z.ret>0).mean(),len(z),(z.xi-z.ti).mean()))
    if tag=="基準":q.to_parquet(f"data/base_{g}.parquet")
go("基準")
for k,vs in dict(b=(.03,.075,.10),a=(.75,.85),up=(.005,.02),th=(.7,.9),lk=("rk60",),k=(5,8,15),sl=(.07,.08),tp=(.10,.15,.20),h=(15,30,40),gap=(5,20),delay=(1,2),top=(200,300,600),cost=(.003,.008)).items():
    for x in vs:go(f"{k}={x}",**{k:x})
pd.DataFrame(rows,columns=["tag","g","date","ret","min","win","n","days"]).to_parquet(f"data/stress_{g}.parquet")
