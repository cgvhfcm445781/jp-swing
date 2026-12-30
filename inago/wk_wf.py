"""週次モデルのウォークフォワード再現(jq_model.walk_forward と同じ設定, 目的変数 s3_10)。引数: 出力名 cup特徴量を入れるか(0/1) 偶奇"""
import sys; sys.path[:0]=['src','inago']
import pandas as pd, numpy as np, lightgbm as lgb, os
from jq_model import feats
out,cup,part=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
p=pd.read_parquet('data/jq_panel_f.parquet')
if os.path.exists('data/tdnet_feats.parquet') and out.startswith('td'): p=p.merge(pd.read_parquet('data/tdnet_feats.parquet'),on=['ticker','date'],how='left')
F=feats(p)
if cup:
    c=pd.read_parquet('data/wk_cup.parquet'); p=p.merge(c,on=['ticker','date'],how='left'); F=F+['c_brk','c_dep','c_rim','c_hd','c_prior','c_len','text_any','loose_any','text_bo10','text_hd']
T='s3_10'; p=p[p[T].notna()&(p[T].abs()<.8)]; p[F]=p[F].astype('float32')
for q in list(pd.period_range('2024Q1',p.date.max(),freq='Q'))[part::2]:
    f=f'data/wf_{out}_{q}.parquet'
    if os.path.exists(f): continue
    tr=p[p.date<q.start_time-pd.Timedelta(days=20)]
    m=lgb.LGBMRegressor(n_estimators=400,learning_rate=.03,num_leaves=63,min_child_samples=300,subsample=.7,subsample_freq=1,colsample_bytree=.6,reg_lambda=10,random_state=int(sys.argv[4]) if len(sys.argv)>4 else None,verbose=-1,n_jobs=2).fit(tr[F],tr[T].clip(-.25,.25))
    t=p[(p.date>=q.start_time)&(p.date<=q.end_time)].copy(); t['score']=m.predict(t[F]); t[['date','ticker','score',T,'vol20','val20','S33']].to_parquet(f); print(q,len(tr),flush=True)
print('DONE')
