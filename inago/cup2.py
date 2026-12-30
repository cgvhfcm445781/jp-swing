"""上放れシグナルの選別モデル。2006-21だけで学習→(a)2014-21は過去のみで順次学習 (b)2022-26は固定モデルで採点"""
import sys; sys.path.insert(0,'inago'); from cup import *
import lightgbm as lgb
y=pd.read_parquet('data/cup_y.parquet'); j=pd.read_parquet('data/cup_j.parquet')
F=[f for f in CF+MF if f not in('sec60','lC')]
def fit(tr,n,F=F,k=3):
    tr=tr.dropna(subset=[n]); t=tr[n].clip(-.12,.5)-tr.groupby('Date')[n].transform('mean')*0
    return [lgb.train(dict(objective='regression',learning_rate=.02,num_leaves=8,min_data_in_leaf=300,feature_fraction=.4,bagging_fraction=.6,bagging_freq=1,lambda_l2=30,verbose=-1,num_threads=2,seed=s),lgb.Dataset(tr[F],t),250) for s in range(k)]
pr=lambda M,x,F=F:sum(m.predict(x[F]) for m in M)/len(M)
def rep(lab,x,n):
    r=x[n].dropna(); 
    return f"{lab} n={len(r):4d} 勝率{(r>0).mean()*100:3.0f}% 平均{r.mean()*100:+5.2f}% 日平均{x.loc[r.index].groupby('Date')[n].mean().mean()*100:+5.2f}%" if len(r) else lab+' n=0'
if __name__=='__main__':
    for n in('tp15_sl10_h60','tp20_sl10_h60','tp50_sl10_h120'):
        o=[]
        for yr in range(2012,2022,2):
            te=y[(y.Date>=str(yr))&(y.Date<str(yr+2))]; M=fit(y[y.Date<pd.Timestamp(str(yr))-pd.Timedelta(days=190)],n,k=2); o.append(te.assign(p=pr(M,te)))
        o=pd.concat(o); M=fit(y,n); q=j.assign(p=pr(M,j)); print('=====',n)
        for lab,x in(('過去順次2012-21',o),('2022-24',q[q.Date<'2025']),('2025-26',q[q.Date>='2025'])):
            wk=x.Date.dt.strftime('%G%V'); print(rep(f'{lab:12s}全部    ',x,n)); 
            for k in(1,3): print(rep(f'{lab:12s}週上位{k}  ',x[x.groupby(wk).p.rank(ascending=False,method="first")<=k],n))
            for t in(.9,.97,.99): print(rep(f'{lab:12s}上位{(1-t)*100:.0f}%  ',x[x.p>=o.p.quantile(t)],n),end='\n')
        im=pd.Series(sum(m.feature_importance('gain') for m in M),index=F).sort_values(ascending=False); print('重要度',(im/im.sum()).head(10).round(2).to_dict())
