import pandas as pd,numpy as np,glob,sys
rows=[]
for i in range(4):
    try:o=pd.read_parquet(f"data/mlo_{i}.parquet")
    except Exception:continue
    dt=o.date.values
    # 毎日の予測上位kを候補にし、その平均予測が「過去の」分位を超えた日だけ買う
    for k in(3,5):
        top=o.sort_values(["ti","s"],ascending=[True,False]).groupby("ti").head(k)
        day=top.groupby("ti").s.mean()
        for ql in(.9,.95,.98,.99):
            th=day.expanding(500).quantile(ql).shift(1);ok=day.index[day>th];z=top[top.ti.isin(ok)&top[f"y{i}"].notna()]
            last={};keep=[]
            for t,s,x in zip(z.ti,z.si,z[f"x{i}"]):
                f=last.get(s,-1)<=t;keep.append(f)
                if f:last[s]=x
            z=z[np.array(keep,bool)]
            for p,a,b in(("13-17","2011","2018"),("18-21","2018","2022"),("22-26","2022","2027")):
                q=z[(z.date>=a)&(z.date<b)];r=q[f"y{i}"];B=q.groupby("ti")[f"y{i}"].mean()
                rows.append(dict(m=i,k=k,q=ql,p=p,n=len(r),mon=q.date.dt.to_period("M").nunique(),win=(r>0).mean(),mean=r.mean(),worst=r.min(),bwin=(B>0).mean(),bmean=B.mean(),bworst=B.min()))
X=pd.DataFrame(rows);pd.set_option("display.width",200);print(X.pivot_table(index=["m","k","q"],columns="p",values=["n","mon","win","mean","worst"]).round(3).to_string())
for i in range(4):
    try:o=pd.read_parquet(f"data/mlo_{i}.parquet",columns=["date","s",f"y{i}"])
    except Exception:continue
    print(i,"base",o.groupby(o.date.dt.year)[f"y{i}"].mean().round(4).to_dict())
