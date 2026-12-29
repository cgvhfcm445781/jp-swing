import glob, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(8) as ex: b=pd.concat(ex.map(pd.read_parquet,sorted(glob.glob('data/yh/*.parquet'))),ignore_index=True)
b['Date']=pd.to_datetime(b.Date).astype('datetime64[ns]'); b=b.drop_duplicates(['Code','Date']).sort_values(['Code','Date']).reset_index(drop=True)
nd=b.groupby('Date').Code.size(); b=b[b.Date.isin(nd[nd>300].index)].reset_index(drop=True)
bad=(b.O<=0)|(b.L<=0)|(b.H<b[['O','C']].max(axis=1)*.999)|(b.L>b[['O','C']].min(axis=1)*1.001)|b.O.isna(); print('bad行',bad.sum()); b=b[~bad].reset_index(drop=True)
g=b.groupby('Code',sort=False); gs=lambda s:s.groupby(b.Code,sort=False)
for c in 'OHLC': b['Adj'+c]=b[c]
b['Va']=b.C*b.V; b['pc']=g.C.shift(); b['r1']=b.C/b.pc-1
# 分割調整漏れ・異常値: 1日±45%超の銘柄日は前後5日を除外
j=(b.r1.abs()>.45).astype(int); b['jump']=gs(j).transform(lambda x:x.rolling(61,center=True,min_periods=1).max())
for n in(2,3,5,10,20,60): b[f'r{n}']=b.C/g.C.shift(n)-1
b['vol_ma20']=gs(b.Va).transform(lambda x:x.rolling(20,min_periods=10).mean().shift()); b['vr']=b.Va/b.vol_ma20
b['sd20']=gs(b.r1).transform(lambda x:x.rolling(20).std().shift())
for n in(60,250): b[f'hh{n}']=b.C/gs(b.H).transform(lambda x:x.rolling(n,min_periods=20).max().shift())-1
for n in(5,25,75): b[f'd{n}']=b.C/gs(b.C).transform(lambda x:x.rolling(n).mean())-1
b['mx20']=gs(b.r1).transform(lambda x:x.rolling(20,min_periods=5).max()); b['mx60']=gs(b.r1).transform(lambda x:x.rolling(60,min_periods=5).max())
b['clv']=(b.C-b.L)/(b.H-b.L).replace(0,np.nan); b['gap']=b.O/b.pc-1; b['body']=b.C/b.O-1
f=(b.H==b.L)&(b.C==b.O); b['UL']=((b.r1>.1)&(b.C>=b.H)).astype('int8'); b['LL']=((b.r1<-.1)&(b.C<=b.L)).astype('int8')  # 近似
b['lockU']=b.UL; b['age']=g.cumcount()
mk=b[(b.vol_ma20>5e7)].groupby('Date').agg(mk_r1=('r1','median'),mk_br=('d25',lambda x:(x>0).mean()),mk_d25=('d25','median'),nLL=('LL','sum'),nl=('C','size')).reset_index()
b=b.merge(mk,on='Date',how='left').sort_values(['Code','Date']).reset_index(drop=True); b=b[b.Date<'2022-01-01'].reset_index(drop=True)
b.to_parquet('data/ypanel.parquet'); print(b.shape,b.Date.min(),b.Date.max(),b.Code.nunique()); print(b[b.vol_ma20>5e7].groupby(b.Date.dt.year).Code.nunique().to_dict())
