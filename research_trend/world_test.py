import sys;sys.path.insert(0,"research_trend")
from crash import *
from rs_test import ev
g=sys.argv[1]
f={"JQ":"data/jq_all.parquet","JPYF":"data/yf_clean.parquet"}.get(g,f"data/wc_{g}.parquet")
d=pd.read_parquet(f);n=d.groupby("date").ticker.size();d=d[d.date.isin(n[(n>=60)&(n>n.rolling(250,min_periods=1).median()*.5)].index)]
jp=g in("JQ","JP0","JPYF")
if not jp:
    for c in("open","high","low","close"):d[c]=d[c]*1000.
else:
    v=d.groupby("ticker").value.transform(lambda x:x.rolling(20,min_periods=15).mean());ok=d.assign(v=v);ok=ok[(ok.v.groupby(ok.date).rank(ascending=False)<=400)&(ok.v>3e8)].ticker.unique();d=d[d.ticker.isin(ok)]
M=mats(d);F=build(M,{} if not jp else sec,400,3e8 if jp else 0.)
X,b=ev(M,F,(("1970","2027"),));X["g"]=g;b["g"]=g;X.to_csv(f"data/wt_{g}.csv",index=False)
m=F["m"];dd=first(((m.b25min.rolling(5).min()<.05)&(m.adv>.80)&(m.m1>.01)).fillna(False).values,10)
s=pick(F,F["rk120"]>.8,-F["d25"],10,days=dd);o=[]
for tp,h,sl in((.12,20,.095),(.12,40,.095),(.2,40,.095),(.12,40,.07)):o.append(run(M,s,dedupe=False,sl=sl,tp=tp,hold=h,limit=1).assign(tp=tp,h=h,sl=sl,g=g))
pd.concat(o).to_parquet(f"data/wtr_{g}.parquet")
