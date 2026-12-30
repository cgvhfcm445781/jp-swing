"""現在上場の全普通株の20年日足をYahoo chart APIから取得（分割・配当調整済みに変換）"""
import json,requests,pandas as pd,numpy as np,time
from concurrent.futures import ThreadPoolExecutor
m=pd.DataFrame(json.load(open("data/master.json"))["data"]);m=m[(m.Code.str[4]=="0")&(m.S33!="9999")]
S=requests.Session();S.headers["User-Agent"]="Mozilla/5.0"
def one(c):
    for a in range(4):
        try:
            r=S.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{c}.T",params=dict(period1=1104537600,period2=1798600000,interval="1d"),timeout=30)
            if r.status_code==404:return None
            if r.status_code!=200:time.sleep(3*(a+1));continue
            j=r.json()["chart"]["result"][0];q=j["indicators"]["quote"][0]
            d=pd.DataFrame(dict(date=pd.to_datetime(j["timestamp"],unit="s")+pd.Timedelta(hours=9),**{k:q[k] for k in("open","high","low","close","volume")},adj=j["indicators"]["adjclose"][0]["adjclose"]))
            d["date"]=d.date.dt.normalize();d["value"]=d.close*d.volume;f=d.adj/d.close
            for k in("open","high","low","close"):d[k]*=f
            d["ticker"]=c+".T";return d.drop(columns=["adj","volume"]).dropna(subset=["close"])
        except Exception:time.sleep(2)
t=time.time()
with ThreadPoolExecutor(8) as ex:o=[x for x in ex.map(one,m.Code.str[:4]) if x is not None and len(x)>300]
d=pd.concat(o,ignore_index=True)
for c in("open","high","low","close","value"):d[c]=d[c].astype("float32")
d.to_parquet("data/yf_all.parquet");print(len(m),len(o),d.shape,d.date.min(),d.date.max(),round(time.time()-t))
