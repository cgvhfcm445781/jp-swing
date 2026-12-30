import itertools;from etf_lib import *
d=clean(pd.read_parquet("data/etf.parquet"));pickle.dump(d,open("data/etf_clean.pkl","wb"))
rr=d.groupby("ticker").close.pct_change().abs();print("max |r| after clean",d.assign(r=rr).groupby("ticker").r.max().sort_values().tail(5).to_dict())
rows=[]
for g in("US","IX","JP"):
    x=d[(d.grp==g)&(d.date<"2018-01-01")&(d.date>="1970-01-01")];M=mats(x);F=efeat(M);A=F["age"]>260
    up=(F["d200"]>0)&(F["s200"]>0)
    R={"any":A,"up":A&up,"up_lowv":A&up&(F["v60"]<.12),"up_midv":A&up&(F["v60"]<.16),"up_hi_lowv":A&up&(F["v60"]<.14)&(F["hi250"]>-.02),
       "mom_lowv":A&up&(F["v60"]<.15)&(F["r120"]>.12),"mom12_lowv":A&up&(F["v60"]<.15)&(F["r250"]>.2),"pull_lowv":A&up&(F["v250"]<.16)&(F["r20"]<-.03),
       "dd_turn":A&(F["dd60"]<-.2)&(F["d50"]>.03)&(F["r20"]>.05),"dd_turn2":A&(F["dd60"]<-.2)&(F["d200"]>0)&(F["r60"]>.1),
       "vol_contract":A&up&(F["v20"]<.7*F["v250"])&(F["hi250"]>-.03)}
    for (n,m),sl,tp,h in itertools.product(R.items(),(.07,.09),(.08,.1,.13,.18),(120,250)):
        q=run(M,sigs(m),sl=sl,tp=tp,hold=h,limit=1);rows.append(dict(g=g,rule=n,sl=sl,tp=tp,hold=h,**st(q)))
X=pd.DataFrame(rows);X.to_csv("data/ex_etf.csv",index=False);pd.set_option("display.width",200)
Y=X[(X.sl==.09)&(X.hold==250)&X.tp.isin([.1,.13])];print(Y.pivot_table(index="rule",columns=["g","tp"],values=["win","mean","n"]).round(3).to_string())
print(X[X.n>=40].sort_values("mean",ascending=False).head(25).round(3).to_string())
