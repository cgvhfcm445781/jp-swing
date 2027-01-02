import sys; sys.path.insert(0,'src')
import pandas as pd, numpy as np
from edinet_feats import attach_date
from jq_data import calendar
e=pd.read_parquet('data/edinet/events.parquet')
days=[pd.Timestamp(d) for d in calendar('2022-01-03','2026-12-30')]; e=attach_date(e,days)
bad=e[((e.cat=='policy')&(e.chg<=-0.01))|e.short_sale].copy()
print("悪材料イベント", len(bad))
o=pd.read_parquet('data/oos_td_s3_10.parquet'); q=o[(o.val20>1e9)&(o.vol20<0.03)&(o.date>='2024-03-25')].copy()
q['wk']=q.date.dt.to_period('W'); q=q[q.date==q.groupby('wk').date.transform('min')]
di={d:i for i,d in enumerate(days)}
bad['i']=bad.date.map(di); q['i']=q.date.map(di)
bi=bad.groupby('ticker').i.apply(list).to_dict()
def hit(r,N): return any(0<=r.i-x<N for x in bi.get(r.ticker,[]))
q=q.sort_values('score',ascending=False)
def rep(t,nm):
    t=t[t.date>='2024-04-01']; w=t.groupby('date').s3_10.mean()
    print(f"{nm:22s} n={len(t)} 勝率{(t.s3_10>0).mean():.1%} 平均{t.s3_10.mean():+.2%} 最悪{t.s3_10.min():+.1%} 週勝率{(w>0).mean():.0%}")
base=q.groupby('date').head(3); rep(base,"現行")
for N in [5,10,20,40,60]:
    q['h']=[hit(r,N) for r in q.itertuples()]
    b=base.merge(q[['date','ticker','h']],on=['date','ticker']); b=b[b.date>='2024-04-01']
    print(f"  直近{N}日にイベントがあった現行の選定銘柄: {b.h.sum()}件 その成績 平均{b[b.h].s3_10.mean():+.2%} 勝率{(b[b.h].s3_10>0).mean():.0%}")
    rep(q[~q.h].groupby('date').head(3),f"直近{N}営業日を除外")
