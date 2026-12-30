import sys; sys.path.insert(0,'inago'); from cup import *
def mk(p):
    m=pd.read_parquet(p,columns=['Date','mk_br']).drop_duplicates('Date').set_index('Date').mk_br.sort_index(); return m
R=[]
for w,p in(('y','data/ypanel.parquet'),('j','data/panel.parquet')):
    d=pd.read_parquet(f'data/cup_{w}.parquet'); m=mk(p)
    for n in(40,90): d[f'pn{n}']=d.Date.map(m.rolling(n,min_periods=5).min())
    R.append(d)
d=pd.concat(R); print('重複期間なし',d.groupby('Code').Date.apply(lambda x:x.duplicated().any()).sum()==0)
txt=d.depth.between(.12,.35)&d.rim.between(.93,1.07)&(d.prior>.3)&(d.hdep<.12)
T={'カップ全部':d.depth>0,'教科書':txt,'総悲観(5%未満)から40日以内':d.pn40<.05,'総悲観から90日以内':d.pn90<.05,'教科書+総悲観90日以内':txt&(d.pn90<.05),'教科書+準悲観(10%)90日以内':txt&(d.pn90<.10),'教科書+悲観なし':txt&(d.pn90>=.10)}
P=[('2006-13','2006','2014'),('2014-21','2014','2022'),('2022-24','2022','2025'),('2025-26','2025','2027')]
for n in('tp10_sl10_h60','tp20_sl10_h60','tp50_sl10_h120'):
    print('==',n)
    for k,mm in T.items():
        x=d[mm].dropna(subset=[n]); x=x.assign(q=x.Date.dt.to_period('Q')); z=x.groupby('q')[n].mean()
        print(f"  {k:18s}",' | '.join((lambda u:f"{p} n{len(u)} {(u[n]>0).mean()*100:.0f}% {u[n].mean()*100:+.1f}" if len(u) else f"{p} なし")(x[(x.Date>=a)&(x.Date<b)]) for p,a,b in P),f'| 四半期{len(z)}中プラス{(z>0).sum()}')
for n in('tp20_sl10_h60','tp50_sl10_h120'):
    for p,a,b in P:
        for k in('カップ全部','教科書'): x=d[T[k]&(d.Date>=a)&(d.Date<b)].dropna(subset=[n]); print(n,p,k,f"カップ{x[n].mean()*100:+.1f} 同日の全銘柄{x['mkt_'+n].mean()*100:+.1f} 差{(x[n]-x['mkt_'+n]).mean()*100:+.1f}")
