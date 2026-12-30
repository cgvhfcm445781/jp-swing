import itertools;from etf_lib import *
d=pickle.load(open("data/etf_clean.pkl","rb"));rows=[]
lev=[];Q={}
for g in("US","IX","JP"):
    x=d[(d.grp==g)&(d.date<"2018-01-01")&(d.date>="1980-01-01")];M=mats(x);F=efeat(M);A=(F["age"]>260)&(F["d200"]>0)&(F["s200"]>0)
    if g=="JP":A&=(M["value"].rolling(20,min_periods=10).median()>1e7)
    for v,hi,mo in itertools.product((.10,.12,.14),(-.02,-.05,-1),(0,.08,.15)):
        m=A&(F["v60"]<v)&(F["hi250"]>hi)&(F["r120"]>mo);s=sigs(m)
        for sl,tp,h in itertools.product((.06,.07,.08,.09),(.10,.12,.15),(250,375)):
            q=run(M,s,sl=sl,tp=tp,hold=h,limit=1);z=st(q)
            if z["n"]:z.update(sumr=q.ret.sum(),w=(q.ret>0).sum(),o10=(q.ret<-.10).sum())
            rows.append(dict(g=g,v=v,hi=hi,mo=mo,sl=sl,tp=tp,h=h,**z))
X=pd.DataFrame(rows);X.to_csv("data/ref_etf.csv",index=False);pd.set_option("display.width",220)
P=X.groupby(["v","hi","mo","sl","tp","h"]).agg(n=("n","sum"),w=("w","sum"),s=("sumr","sum"),o10=("o10","sum"),worst=("worst","min"),minwin=("win","min"),minmean=("mean","min")).reset_index()
P["win"]=P.w/P.n;P["mean"]=P.s/P.n
for k in["v","hi","mo","sl","tp","h"]:print(P.groupby(k)[["n","win","mean","o10","worst"]].mean().round(3).to_string())
print(P[(P.n>150)&(P.win>=.7)&(P["mean"]>=.05)].sort_values("mean",ascending=False).drop(columns=["w","s"]).round(3).head(40).to_string())
