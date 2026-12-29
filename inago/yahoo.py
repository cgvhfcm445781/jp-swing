"""Yahoo chart APIで2005年〜の日足を取得(現存銘柄のみ=生存者バイアスあり)"""
import requests, os, sys, time, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
b=pd.read_parquet('data/panel.parquet',columns=['Code','Date']); last=b.groupby('Code').Date.max(); codes=[c[:4] for c in last[last>='2026-12-20'].index]
os.makedirs('data/yh',exist_ok=True); H={"User-Agent":"Mozilla/5.0"}; se=requests.Session()
def one(c):
    f=f'data/yh/{c}.parquet'
    if os.path.exists(f): return 0
    for a in range(5):
        try: r=se.get(f"https://query{1+a%2}.finance.yahoo.com/v8/finance/chart/{c}.T",params=dict(period1=1104537600,period2=1798500000,interval="1d"),headers=H,timeout=30)
        except requests.RequestException: time.sleep(3); continue
        if r.status_code==429: time.sleep(20); continue
        if r.status_code!=200: return -1
        x=r.json()['chart']['result'][0]
        if 'timestamp' not in x: return -1
        q=x['indicators']['quote'][0]; d=pd.DataFrame(dict(Date=(pd.to_datetime(x['timestamp'],unit='s')+pd.Timedelta(hours=9)).normalize(),O=q['open'],H=q['high'],L=q['low'],C=q['close'],V=q['volume'])); d['Code']=c+'0'
        d.dropna(subset=['C']).to_parquet(f); return 1
    return -2
if __name__=='__main__':
    t=time.time()
    with ThreadPoolExecutor(8) as ex: r=list(ex.map(one,codes))
    print('ALL DONE',len(codes),pd.Series(r).value_counts().to_dict(),round(time.time()-t))
