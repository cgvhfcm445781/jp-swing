"""乱数だけを変えたモデルのばらつきと、平均化(アンサンブル)の効果"""
import sys; sys.path.insert(0,'inago'); pre=sys.argv[1] if len(sys.argv)>1 else 'nt'; sys.argv=['x','nt']
import wk_eval as e, pandas as pd, glob, numpy as np
def load(n):
    p=pd.concat([pd.read_parquet(f) for f in glob.glob(f'data/wf_{n}_*.parquet')]); q=p[(p.val20>1e9)&(p.vol20<.03)&(p.date>='2024-04-01')].copy(); q['wk']=q.date.dt.to_period('W'); return q[q.date==q.groupby('wk').date.transform('min')]
S=[]; ns=[pre]+[f'{pre}s{i}' for i in range(1,5)]
for n in ns: w=load(n); S.append(w.set_index(['date','ticker']).score); e.rep(f'乱数違い {n}',e.pk(w,w.score))
w=load(pre).set_index(['date','ticker']); w['m']=sum(s.reindex(w.index) for s in S)/len(S); w=w.reset_index(); en=e.pk(w,w.m); e.rep('5モデル平均',en)
P=[set(map(tuple,e.pk(x:=load(n),x.score)[['date','ticker']].values)) for n in ns]; print('モデル同士の銘柄一致率',np.round([len(P[a]&P[b])/len(P[a]) for a in range(5) for b in range(a)],2))
g=np.random.default_rng(0); r=[]
f=w[['date','wk',e.T]]; 
for k in range(300): z=f.assign(u=g.random(len(f))); z=z[z.groupby('date').u.rank(method='first')<=3]; r.append(((z[e.T]>0).mean()*100,z[e.T].mean()*100))
r=np.array(r); print('無作為3銘柄(300回): 勝率 平均%.1f 上位5%%%.1f / 平均損益 %.2f 上位5%%%.2f'%(r[:,0].mean(),np.percentile(r[:,0],95),r[:,1].mean(),np.percentile(r[:,1],95)))
w=w.merge(e.c,on=['ticker','date'],how='left'); w['rk']=w.groupby('date').m.rank(ascending=False)
e.BW=en.groupby('wk')[e.T].mean(); e.base=en
for k in('text_any','loose_any'):
    for N in(10,20,30): e.rep(f'5モデル平均+上位{N}内{k}優先',e.pk(w,w.m+((w[k]==1)&(w.rk<=N))*10))
t=pd.read_csv('results/trades_weekly_v2.csv',parse_dates=['date']); print('記録との一致率',len(t.merge(en[['date','ticker']],on=['date','ticker']))/len(t))
