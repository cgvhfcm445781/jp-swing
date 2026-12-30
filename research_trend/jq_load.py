"""J-Quants 全普通株(上場廃止込み) → 検証用形式。2022-26の銘柄別業種は現在マスタ(廃止銘柄は業種なし)"""
import pandas as pd,glob,json
f=sorted(glob.glob("data/jq/bars/*.parquet"));b=pd.concat([pd.read_parquet(x,columns=["Date","Code","AdjO","AdjH","AdjL","AdjC","Va"]) for x in f if pd.read_parquet(x).shape[0]])
b=b.rename(columns={"Date":"date","AdjO":"open","AdjH":"high","AdjL":"low","AdjC":"close","Va":"value"});b=b[b.Code.str[4]=="0"].dropna(subset=["close"]);b["date"]=pd.to_datetime(b.date).astype("datetime64[ns]")
m=pd.DataFrame(json.load(open("data/master.json"))["data"]);etf=set(m[m.S33=="9999"].Code);b=b[~b.Code.isin(etf)];b["ticker"]=b.Code.str[:4]+".T"
live=set(m.Code);n=b.Code.nunique();print("files",len(f),"codes",n,"上場廃止",len(set(b.Code)-live),b.date.min(),b.date.max())
b.drop(columns="Code").drop_duplicates(["ticker","date"]).to_parquet("data/jq_all.parquet")
