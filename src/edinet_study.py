import sys; sys.path.insert(0,'src')
import pandas as pd, numpy as np
from edinet_feats import attach_date
e=pd.read_parquet('data/edinet/events.parquet'); print("提出日範囲", e.submit.min().date(), e.submit.max().date())
p=pd.read_parquet('data/jq_panel.parquet', columns=['date','ticker','val20','vol20','s3_10','xhold10'])
p=p[p.val20>1e8]
days=sorted(p.date.unique()); e=attach_date(e, days)
p['ex']=p.xhold10-p.groupby('date').xhold10.transform('mean'); p['ex_s']=p.s3_10-p.groupby('date').s3_10.transform('mean')
m=e.merge(p,on=['ticker','date'],how='inner'); print("紐付いたイベント", len(m))
m['dir']=np.where(m.is_new,'新規5%超',np.where(m.chg>=0.01,'増加≥1pt',np.where(m.chg<=-0.01,'減少≥1pt','小変化')))
def r(g): return pd.Series({'n':len(g),'10日超過':g.ex.mean(),'t値':g.ex.mean()/g.ex.std()*np.sqrt(len(g)),'s3_10勝率':(g.s3_10>0).mean(),'s3_10平均':g.s3_10.mean(),'同日全体との差':g.ex_s.mean()})
pd.set_option('display.width',200)
print(m.groupby(['cat','dir']).apply(r).round(4).query('n>=100').to_string())
print(m.groupby('dir').apply(r).round(4))
m.to_parquet('/tmp/claude-0/s/799661427128/scratchpad/ev_m.parquet')
