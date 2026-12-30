import pandas as pd,numpy as np
T=pd.concat([pd.read_parquet(f"data/stress_{g}.parquet") for g in("JP0","JPYF")]);J=pd.read_parquet("data/stress_JQ.parquet");pd.set_option("display.width",200)
# 2022年以降は上場廃止込みのJ-Quantsに差し替え
T=pd.concat([T[T.date<"2022-02-01"],J]);T["per"]=np.where(T.date<"2006","00-05",np.where(T.date<"2018","06-17","18-26"))
f=lambda t:pd.Series(dict(nb=len(t),bwin=(t.ret>0).mean(),bmean=t.ret.mean(),bworst=t.ret.min(),swin=np.average(t.win,weights=t.n),sworst=t["min"].min(),未使用win=(t.ret[t.per!="06-17"]>0).mean(),未使用mean=t.ret[t.per!="06-17"].mean()))
print(pd.DataFrame({k:f(t) for k,t in T.groupby("tag",sort=False)}).T.round(3).to_string())
b=T[T.tag=="基準"].sort_values("date");print(b[["date","g","ret","min","win","n","days"]].round(3).to_string());print(b.groupby("per").ret.agg(["size","mean","min",lambda x:(x>0).mean()]).round(3))
r=b.ret.values;ep=(b.date.diff().dt.days>60).cumsum().values;rng=np.random.default_rng(0);G=[r[ep==e] for e in np.unique(ep)];print("独立した局面数",len(G))
S=[np.concatenate([G[i] for i in rng.integers(0,len(G),len(G))]) for _ in range(10000)];w=np.array([(s>0).mean() for s in S]);m=np.array([s.mean() for s in S])
print("90%%区間 勝率 %.2f-%.2f 平均 %.3f-%.3f | P(勝率>=70%%)=%.2f P(平均>=5%%)=%.2f 両方=%.2f P(平均<=0)=%.4f"%(*np.quantile(w,[.05,.95]),*np.quantile(m,[.05,.95]),(w>=.7).mean(),(m>=.05).mean(),((w>=.7)&(m>=.05)).mean(),(m<=0).mean()))
