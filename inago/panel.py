"""全普通株(上場廃止含む)のパネル。シグナルはt日引けまでの情報、出口計算用に翌日以降の値を配列で持つ"""
import glob, sys, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
fs = sorted(glob.glob("data/bulk/bars/*.csv.gz"))
rd = lambda f: pd.read_csv(f, dtype={"Code": str, "UL": str, "LL": str, "ExRT": str})
with ThreadPoolExecutor(4) as ex: b = pd.concat(ex.map(rd, fs), ignore_index=True)
b = b[b.Code.str[4] == "0"].drop_duplicates(["Code", "Date"]).sort_values(["Code", "Date"]).reset_index(drop=True)
# 調整係数: その日より後の AdjFactor の累積積
cf = b[::-1].groupby("Code", sort=False).AdjFactor.cumprod()[::-1] / b.AdjFactor
for c in "OHLC": b["Adj"+c] = b[c] * cf
for c in ["UL","LL"]: b[c] = (b[c].astype(str) == "1").astype("int8")
b["Date"] = pd.to_datetime(b.Date).astype("datetime64[ns]")
import os
def _ms(f):
    m = pd.read_csv(f, dtype=str); ds = sorted(m.Date.unique()); return m[m.Date.isin([ds[0], ds[-1]])]   # 月初・月末時点の銘柄マスタ
ms = pd.concat([_ms(f) for f in sorted(glob.glob("data/bulk/master/*.csv.gz"))], ignore_index=True)
ms["Date"] = pd.to_datetime(ms.Date).astype("datetime64[ns]")
ms = ms[["Date","Code","CoName","S33","MktNm","ScaleCat","Mrgn","ProdCat"]].drop_duplicates(["Code","Date"])
etf = set(ms[(ms.S33 == "9999") | (ms.MktNm.astype(str).str.contains("PRO"))].Code)
b = b[~b.Code.isin(etf)]
b = pd.merge_asof(b.sort_values("Date"), ms.sort_values("Date"), on="Date", by="Code", direction="backward")
b = b.dropna(subset=["S33"]).sort_values(["Code","Date"]).reset_index(drop=True)
cal = np.sort(b.Date.unique()); b["di"] = np.searchsorted(cal, b.Date.values).astype("int32")
T = [(100,30),(200,50),(500,80),(700,100),(1000,150),(1500,300),(2000,400),(3000,500),(5000,700),(7000,1000),(10000,1500),(15000,3000),(20000,4000),(30000,5000),(50000,7000),(70000,10000),(100000,15000),(150000,30000)]
g = b.groupby("Code", sort=False)
b["pc"] = g.C.shift() * b.AdjFactor                       # 当日基準の前日終値
idx = np.searchsorted([t[0] for t in T], b.pc.fillna(1e5).values, side="right").clip(0, len(T)-1)
b["lim"] = np.array([t[1] for t in T])[idx]
b["lockU"] = ((b.UL == 1) & (b.C >= b.H) & (b.C >= b.pc + b.lim*0.98)).astype("int8")   # 引けストップ高
r = b.AdjC / g.AdjC.shift() - 1; b["r1"] = r
def gs(s): return s.groupby(b.Code, sort=False)
for n in (2,3,5,10,20,60): b[f"r{n}"] = b.AdjC / g.AdjC.shift(n) - 1
for n in (5,20,60): b[f"vol_ma{n}"] = gs(b.Va).transform(lambda x: x.rolling(n, min_periods=n//2).mean().shift())
b["vr"] = b.Va / b.vol_ma20; b["vr60"] = b.Va / b.vol_ma60
b["sd20"] = gs(r).transform(lambda x: x.rolling(20).std().shift())
for n in (20,60,250): b[f"hh{n}"] = b.AdjC / gs(b.AdjH).transform(lambda x: x.rolling(n, min_periods=20).max().shift()) - 1
for n in (5,25,75): b[f"d{n}"] = b.AdjC / gs(b.AdjC).transform(lambda x: x.rolling(n).mean()) - 1
b["clv"] = (b.AdjC-b.AdjL)/(b.AdjH-b.AdjL).replace(0,np.nan)
b["gap"] = b.AdjO/g.AdjC.shift()-1; b["body"] = b.AdjC/b.AdjO-1; b["rng"] = b.AdjH/b.AdjL-1
b["ul5"] = gs(b.UL).transform(lambda x: x.rolling(5,min_periods=1).sum()); b["ul20"] = gs(b.UL).transform(lambda x: x.rolling(20,min_periods=1).sum())
b["mx20"] = gs(r).transform(lambda x: x.rolling(20,min_periods=5).max())
up = (r > 0).astype(int); b["streak"] = up.groupby([b.Code, (up == 0).groupby(b.Code).cumsum()]).cumsum()
b["age"] = g.cumcount()
mk = b[b.vol_ma20 > 5e7].groupby("Date").agg(mk_r1=("r1","median"), mk_br=("d25",lambda x:(x>0).mean()), mk_d25=("d25","median"), nul=("UL","sum")).reset_index()
b = b.merge(mk, on="Date", how="left").sort_values(["Code","di"]).reset_index(drop=True)
f = b.select_dtypes("float64").columns; b[f] = b[f].astype("float32") if len(f) else b[f]
b.to_parquet("data/panel.parquet"); print(b.shape, b.Date.min(), b.Date.max(), b.Code.nunique(), b.UL.sum(), b.lockU.sum())
