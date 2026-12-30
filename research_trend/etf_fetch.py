"""テーマ/業種/国別ETFと指数の長期日足（調整後OHLC、生OHLCと出来高も保持）"""
import requests,pandas as pd,time
from concurrent.futures import ThreadPoolExecutor
G={"JP":"1306 1321 1343 1540 1541 1542 1543 1545 1547 1550 1557 1577 1489 1478 1615 1617 1618 1619 1620 1621 1622 1623 1624 1625 1626 1627 1628 1629 1630 1631 1632 1633 1655 1657 1658 1659 1671 1678 1680 1681 2516 2558 2563 2559 2631 2644 2646 200A 213A 1591 1311 1308 1330 1346 1348 1325 1322 1309 1546 1552 1554 1555 1597 1698 1577 2529 2530 2621 2628 2638 2641 2836 1649 1651 2080 1326 1328 1329 1475 1476 1547".split(),
"US":"SPY QQQ DIA IWM MDY XLK XLF XLE XLI XLV XLY XLP XLU XLB SMH SOXX IBB XBI IYR VNQ XHB XRT KRE KBE XME GDX GLD SLV USO DBC TLT EWJ EWZ EWG EWU EWC EWA EWH EWY EWT EWS EWW EFA EEM VGK FXI INDA ITA IGV XOP OIH KIE IYT ITB MTUM USMV QUAL VTV VUG IWF IWD VT VTI DXJ HYG LIT TAN URA BOTZ PAVE CIBR SKYY ARKK COPX REMX".split(),
"IX":"^N225 ^GSPC ^IXIC ^DJI ^GDAXI ^FTSE ^FCHI ^HSI ^KS11 ^TWII ^AXJO ^GSPTSE ^BSESN ^SSMI ^AEX ^STI ^JKSE ^BVSP ^MXX ^SOX ^NDX ^RUT ^IBEX ^OMX ^NSEI".split()}
S=requests.Session();S.headers["User-Agent"]="Mozilla/5.0"
def one(a):
    g,c=a;t=c+".T" if g=="JP" else c
    for k in range(4):
        try:
            r=S.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{t}",params=dict(period1=-1500000000,period2=1798600000,interval="1d"),timeout=40)
            if r.status_code==404:return None
            if r.status_code!=200:time.sleep(3);continue
            j=r.json()["chart"]["result"][0];q=j["indicators"]["quote"][0]
            d=pd.DataFrame(dict(date=(pd.to_datetime(j["timestamp"],unit="s")+pd.Timedelta(seconds=j["meta"]["gmtoffset"])).normalize(),**{k:q[k] for k in("open","high","low","close","volume")},adj=j["indicators"].get("adjclose",[{"adjclose":q["close"]}])[0]["adjclose"]))
            d["value"]=d.close*d.volume;f=d.adj/d.close
            for k in("open","high","low","close"):d[k]*=f
            d["ticker"]=t;d["grp"]=g;return d.dropna(subset=["close"])
        except Exception as e:time.sleep(2)
with ThreadPoolExecutor(8) as ex:o=[x for x in ex.map(one,sorted({(g,c) for g,l in G.items() for c in l})) if x is not None and len(x)>300]
d=pd.concat(o,ignore_index=True).drop_duplicates(["ticker","date"]);d.to_parquet("data/etf.parquet")
s=d.groupby(["grp","ticker"]).agg(a=("date","min"),b=("date","max"),n=("date","size"),v=("value",lambda x:x.tail(60).median()/1e6)).reset_index()
r=d.sort_values(["ticker","date"]);r["r"]=r.groupby("ticker").close.pct_change();s["maxabs"]=s.ticker.map(r.groupby("ticker").r.apply(lambda x:x.abs().max()));s["badopen"]=s.ticker.map((r.open==0).groupby(r.ticker).sum())
print(s.round(2).to_string())
