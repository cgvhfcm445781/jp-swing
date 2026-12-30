import sys, glob; import numpy as np, pandas as pd
nm=sys.argv[1]; p=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'data/wf_{nm}_*.parquet'))]); c=pd.read_parquet('data/wk_cup.parquet').drop_duplicates(['ticker','date'])
p=p.merge(c,on=['ticker','date'],how='left'); T='s3_10'; q=p[(p.val20>1e9)&(p.vol20<.03)&(p.date>='2024-04-01')].copy(); q['wk']=q.date.dt.to_period('W')
q['rk']=q.groupby('date').score.rank(ascending=False,method='first'); CUP=['text_any','text_bo10','text_hd','loose_any']
for k in CUP: q[k]=q[k].fillna(0)
w=q[q.date==q.groupby('wk').date.transform('min')].copy()
def pk(w,s): return w.assign(_s=s).sort_values(['date','_s'],ascending=[True,False]).groupby('date').head(3)
base=pk(w,w.score); BW=base.groupby('wk')[T].mean(); g=np.random.default_rng(0)
def rep(lab,x):
    r=x[T]; y=x.date.dt.year; d=(x.groupby('wk')[T].mean()-BW).dropna(); bs=[d.values[g.integers(0,len(d),len(d))].mean() for _ in range(4000)]
    ch=1-len(x.merge(base[['date','ticker']],on=['date','ticker']))/len(x)
    print(f"{lab:34s} n={len(x)} 勝率{(r>0).mean()*100:.1f}% 平均{r.mean()*100:+.2f}% 最悪{r.min()*100:.1f}% 入替{ch*100:3.0f}% 差{d.mean()*100:+.2f}[{np.percentile(bs,2.5)*100:+.2f},{np.percentile(bs,97.5)*100:+.2f}] "+' '.join(f"{k}:{(r[y==k]>0).mean()*100:.0f}/{r[y==k].mean()*100:+.2f}" for k in(2024,2025,2026)))
if __name__=='__main__':
    t=pd.read_csv('results/trades_weekly_v2.csv',parse_dates=['date']); print('記録した426件との銘柄一致率',round(len(t.merge(base[['date','ticker']],on=['date','ticker']))/len(t),3)); 
    rep('現行(上位3)',base); print('現行の選定銘柄がカップだった割合',{k:round(base[k].mean(),3) for k in CUP})
    print('--- ① 予測上位の中でのカップあり/なし(全営業日)')
    for N in(10,30,100,9999):
        x=q[q.rk<=N]
        for k in('text_any','loose_any'):
            a=x[x[k]==1]; b=x[x[k]==0]; dd=(a.groupby('date')[T].mean()-b.groupby('date')[T].mean()).dropna(); wkd=dd.groupby(dd.index.to_period('W')).mean(); se=wkd.std()/np.sqrt(len(wkd))
            print(f"  上位{N:4d} {k:10s} あり n={len(a):6d} {(a[T]>0).mean()*100:.0f}% {a[T].mean()*100:+.2f}% | なし {(b[T]>0).mean()*100:.0f}% {b[T].mean()*100:+.2f}% | 同日差{dd.mean()*100:+.2f} (t={wkd.mean()/se/np.sqrt(2):+.1f}) 年別差",{y:round(v*100,2) for y,v in dd.groupby(dd.index.year).mean().items()})
    print('--- ② カップ優先で選び直し(毎週3銘柄)')
    for k in CUP:
        for N in(10,20,30,50): rep(f'上位{N}内で{k}優先',pk(w,w.score+((w[k]==1)&(w.rk<=N))*10))
        for bn in(.0025,.005,.01): rep(f'{k} 加点{bn*100:.2f}%',pk(w,w.score+w[k]*bn))
