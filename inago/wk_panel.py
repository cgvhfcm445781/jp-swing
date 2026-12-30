"""週次ルール(src/)の検証用パネルを元の関数で再構築（一括CSVから）→ data/jq_panel_f.parquet"""
import sys, glob; sys.path[:0]=['src','inago']
import numpy as np, pandas as pd
from multiprocessing import Pool
from features import per_stock
from jq_panel import day_feats
from jq_model import add_chart, add_events, add_global
from exitvec import add_exit_returns, add_exit_sl
from events import build_events
def f1(gs):
    out=[]
    for t,g in gs:
        x=per_stock(g.drop(columns=['code']),10); x['ticker']=t; x['val20']=g.value.rolling(20).mean().values; out.append(x)
    return pd.concat(out,ignore_index=True)
def par(fn,p,by='ticker',n=4):
    gs=[(t,g) for t,g in p.groupby(by,sort=False)]; ch=[gs[i::16] for i in range(16)]
    with Pool(n) as ex: return pd.concat(ex.map(fn,ch),ignore_index=True)
def f2(gs): return add_chart(pd.concat([g for _,g in gs]))
if __name__=='__main__':
    b=pd.concat([pd.read_csv(f,dtype={'Code':str},usecols=['Date','Code','O','H','L','C','Vo','Va','AdjFactor']) for f in sorted(glob.glob('data/bulk/bars/*.gz'))],ignore_index=True)
    b=b[b.Code.str[4]=='0'].drop_duplicates(['Code','Date']).sort_values(['Code','Date']).reset_index(drop=True)
    cf=b[::-1].groupby('Code',sort=False).AdjFactor.cumprod()[::-1]/b.AdjFactor
    for o,n in zip('OHLC',('open','high','low','close')): b[n]=b[o]*cf
    b['volume']=b.Vo/cf; b=b.rename(columns={'Date':'date','Code':'code','Va':'value'})[['date','code','open','high','low','close','volume','value']]
    b['date']=pd.to_datetime(b.date).astype('datetime64[ns]'); b=b[b.date>='2021-12-20']; b['ticker']=b.code.str[:4]+'.T'
    m=pd.read_csv(sorted(glob.glob('data/bulk/master/*.gz'))[-1],dtype=str); m=m[(m.Date==m.Date.max())&(m.Code.str[4]=='0')]; m['ticker']=m.Code.str[:4]+'.T'
    b=b[~b.ticker.isin(set(m[m.S33=='9999'].ticker))]; b=b.dropna(subset=['close']); b=b[b.groupby('ticker').date.transform('size')>=120]
    p=par(f1,b); print('per_stock',p.shape,flush=True)
    p=p.merge(m.drop_duplicates('ticker').set_index('ticker')[['S33','S17','MktNm','ScaleCat']],left_on='ticker',right_index=True,how='left'); p=day_feats(p); p=add_exit_returns(p); p=add_exit_sl(p,.03,.10)
    p=p[(p.val20>1e8)&(p.r1.abs()<.5)&p.close.gt(0)]; p=par(f2,p); print('chart',p.shape,flush=True)
    f=pd.concat([pd.read_csv(x,dtype=str,keep_default_na=False) for x in sorted(glob.glob('data/bulk/fins/*.gz'))],ignore_index=True); f=f.drop_duplicates('DiscNo'); build_events(f).to_parquet('data/events.parquet')
    p=add_events(p); p=add_global(p); p['wd']=p.date.dt.dayofweek; p['logval']=np.log10(p.val20); p['S33c']=pd.to_numeric(p.S33,errors='coerce'); p['is_rev']=p.is_rev.astype(float)
    p.to_parquet('data/jq_panel_f.parquet'); print('DONE',p.shape,p.date.max())
    t=pd.read_csv('results/trades_weekly_v2.csv',parse_dates=['date']); z=t.merge(p,on=['date','ticker'],suffixes=('_a',''),how='left')
    print('記録との一致:',{c:float(np.isclose(z[c+'_a'],z[c],rtol=1e-3,atol=1e-4).mean().round(3)) for c in('s3_10','x3','vol20','atr','val20')})
