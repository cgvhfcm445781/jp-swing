import sys; sys.path.insert(0,'inago'); from cup import *
y=pd.read_parquet('data/cup_y.parquet')
print('--- 出口別 2006-21 (全シグナル)'); 
for n in EX: r=y[n].dropna(); print(f"{n:16s} 勝率{(r>0).mean()*100:3.0f}% 平均{r.mean()*100:+.2f}%",end=' | ' if n[-3:]!='120' else '\n')
n='tp20_sl10_h60'; print('同日の全銘柄',round(y['mkt_'+n].mean()*100,2))
y['ex']=y[n]-y['mkt_'+n]; A,B=y[y.Date<'2014'],y[y.Date>='2014']; rows=[]
for f in CF+MF:
    if y[f].notna().sum()<1000: continue
    e=y[f].quantile([0,.2,.4,.6,.8,1]).to_numpy().copy(); e[0]-=1e9;e[-1]+=1e9
    if len(np.unique(e))<6: continue
    v=[[x.loc[pd.cut(x[f],e,labels=False)==k,n].mean()*100 for k in range(5)] for x in(A,B)]; w=[(y.loc[pd.cut(y[f],e,labels=False)==k,n]>0).mean()*100 for k in range(5)]
    c=np.corrcoef(v[0],v[1])[0,1]; rows.append((f,c,max(np.add(*v)/2)-min(np.add(*v)/2),np.round(e[1:5],3).tolist(),np.round(v[0],1).tolist(),np.round(v[1],1).tolist(),np.round(w).tolist()))
print('--- 特徴量5分位の平均% (前半2006-13 / 後半2014-21), 勝率'); 
for r in sorted(rows,key=lambda r:-r[1]*r[2]): print(f"{r[0]:7s} 前後半一致{r[1]:+.2f} 幅{r[2]:.1f} 境界{r[3]} {r[4]} {r[5]} 勝率{r[6]}")
