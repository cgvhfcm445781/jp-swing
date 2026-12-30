from multi import *
O,C=panel(US,"2003-01-01");rows=[]
for lb in(126,252,"avg","none"):
    if lb=="none":mom,v=weights(C,252,0,0,0);mom=C.notna().where(C.shift(252).notna()).astype(float).where(lambda x:x>0)+0*C
    else:mom,v=weights(C,lb,0,0,1)
    for N,vt,tp,sl,h in itertools.product((5,8,12) if lb!="none" else (40,),(None,.08,.10,.13),(.08,.10,.13,.16),(.05,.06,.07,.08),(252,)):
        q=trades(O,C,mom,v,N,"iv",tp,sl,h,vt=vt);q=q[q.date<"2015-01-01"];rows.append(dict(lb=str(lb),N=N,vt=vt or 0,tp=tp,sl=sl,**sm(q)))
X=pd.DataFrame(rows);pd.set_option("display.width",200);X.to_csv("data/multi2.csv",index=False)
Z=X[X.lb!="none"]
for c in("lb","N"):print(X.groupby(c)[["n","win","mean","worst","o10","days"]].mean().round(3).to_string())
print(Z.pivot_table(index=["vt","sl"],columns="tp",values=["win","mean","worst","o10"]).round(3).to_string())
g=(X.win>=.7)&(X["mean"]>=.05)&(X.worst>=-.1);print("合格",g.sum(),"/",len(X));print(X[g].sort_values("mean",ascending=False).head(30).round(3).to_string())
