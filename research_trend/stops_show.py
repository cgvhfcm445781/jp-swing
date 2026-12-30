import pandas as pd
T=pd.concat([pd.read_parquet(f"data/stops_{g}.parquet") for g in("JP0","JPYF","JQ")]);T=T[~((T.g=="JPYF")&(T.date>="2022-02-01"))]
T["un"]=(T.date<"2006")|(T.date>="2018");pd.set_option("display.width",220);pd.set_option("display.unicode.east_asian_width",True)
for s,X in T.groupby("set"):
    o={}
    for k,t in X.groupby("var",sort=False):
        n0=len(t);t=t.dropna(subset=["ret"]);b=t.groupby("date").agg(r=("ret","mean"),un=("un","first"));o[k]=dict(取引=len(t),約定率=len(t)/n0,個別勝率=(t.ret>0).mean(),個別平均=t.ret.mean(),個別最悪=t.ret.min(),超過率=(t.ret<-.105).mean(),回=len(b),合計勝率=(b.r>0).mean(),合計平均=b.r.mean(),合計最悪=b.r.min(),未使用勝率=(b.r[b.un]>0).mean(),未使用平均=b.r[b.un].mean())
    print(s);print(pd.DataFrame(o).T.round(3).to_string())
