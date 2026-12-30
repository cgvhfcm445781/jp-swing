import pandas as pd,glob
T=pd.concat(map(pd.read_parquet,glob.glob("data/wtr_*.parquet")));pd.set_option("display.width",200)
for (tp,h,sl),q in T.groupby(["tp","h","sl"]):
    b=q.groupby(["g","date"]).ret.mean().reset_index();r=b.groupby("g").ret.agg(nb="size",bwin=lambda x:(x>0).mean(),bmean="mean",bworst="min");r["win"]=q.groupby("g").ret.apply(lambda x:(x>0).mean());r["worst"]=q.groupby("g").ret.min();print(f"利確{tp} 最長{h} 損切{sl}");print(r.round(3).to_string())
