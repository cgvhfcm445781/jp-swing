"""毎週3銘柄・+50%利確/-10%損切り。週初営業日の引けで選び翌営業日寄付で買い"""
import sys; sys.path.insert(0,'inago')
import glob, numpy as np, pandas as pd, lightgbm as lgb
from sim import S, stat
hold=int(sys.argv[1]); s=S(hi='2026-12-29'); b=s.b
D=np.sort(b.Date.unique()); wk=pd.Series(D).dt.strftime('%G%V'); first=set(pd.Series(D)[~wk.duplicated().values])
for n in(20,60): b[f'hh{n}']=b[f'hh{n}'].astype('float32')
b['mx60']=b.groupby('Code').r1.transform(lambda x:x.rolling(60,min_periods=5).max()); b['r120']=b.AdjC/b.groupby('Code').AdjC.shift(120)-1
b['lC']=np.log(b.C.clip(1)); b['lV']=np.log(b.vol_ma20+1); b['mg']=pd.to_numeric(b.Mrgn,errors='coerce'); b['gr']=b.MktNm.isin(['グロース','マザーズ']).astype(int); b['s33']=pd.to_numeric(b.S33,errors='coerce')
base=((b.C>=100)&(b.vol_ma20>5e7)&(b.Va>3e7)&(b.lockU==0)&(b.age>60)&b.Date.isin(first)).values
f=pd.concat([pd.read_csv(x,dtype={'Code':str},usecols=['DiscDate','Code','DocType','CurPerType','Sales','OP','NP','EPS','FOP','FNP','FEPS','NxFOP','EqAR','ShOutFY'],low_memory=False) for x in sorted(glob.glob('data/bulk/fins/*.gz'))])
for c in['Sales','OP','NP','EPS','FOP','FNP','FEPS','NxFOP','EqAR','ShOutFY']: f[c]=pd.to_numeric(f[c],errors='coerce')
f['Date']=pd.to_datetime(f.DiscDate).astype('datetime64[ns]'); f=f.sort_values(['Code','Date']).reset_index(drop=True); g=f.groupby('Code')
f['fo']=f.FOP.fillna(f.NxFOP); f['rev']=(f.fo-g.fo.shift())/g.fo.shift().abs().replace(0,np.nan)
q=f[f.OP.notna()]; gq=q.groupby(['Code','CurPerType']); f['yo']=(q.OP-gq.OP.shift())/gq.OP.shift().abs().replace(0,np.nan); f['ys']=q.Sales/gq.Sales.shift().replace(0,np.nan)-1
f['sh']=g.ShOutFY.ffill(); f['fd']=f.Date; f['fe']=f.FEPS
f=f.reset_index(drop=True).groupby(['Code','Date'],as_index=False).last().sort_values('Date')
F=['r1','r2','r3','r5','r10','r20','r60','r120','vr','vr60','sd20','hh20','hh60','hh250','d5','d25','d75','clv','gap','body','rng','ul5','ul20','mx20','mx60','streak','age','mk_r1','mk_br','mk_d25','nul','lC','lV','mg','gr','s33','rev','yo','ys','EqAR','fage','cap','per']
R={}
for nm,kw in{'+50/-10':dict(tp=.5,sl=.1),'+50/-20':dict(tp=.5,sl=.2),'+50/損切りなし':dict(tp=.5,sl=.99)}.items(): R[nm]=s.run(base,hold=hold,**kw).set_index('i')
t=R['+50/-10']; x=b.loc[t.index]; x=x.assign(i=x.index).sort_values('Date'); x=pd.merge_asof(x,f[['Code','Date','rev','yo','ys','EqAR','sh','fd','fe']],on='Date',by='Code').set_index('i')
x['fage']=(x.Date-x.fd).dt.days; x['cap']=np.log(x.C*x.sh+1); x['per']=x.fe/x.C
x['di']=np.searchsorted(D,x.Date.values); x=x[x.di<len(D)-hold-2]; t=t.loc[x.index]
print(f'=== 保有上限{hold}日  全候補の実力'); 
for nm,q in R.items(): q=q.loc[x.index]; print(f'  {nm:12s}+50%到達 {(q.ret>.45).mean()*100:.2f}%  勝率{(q.ret>0).mean()*100:.0f}%  平均{q.ret.mean()*100:+.2f}%')
h=(t.ret>.45); c=h.groupby(x.Date).sum(); print('  週あたりの達成銘柄数(後から見れば) 中央値',c.median(),' 3銘柄以上ある週',f'{(c>=3).mean()*100:.0f}%','/候補',int(x.groupby('Date').size().median()))
def rk(col,sc): return sc.groupby(x.Date.loc[sc.index]).rank(ascending=False,method='first')
P={}
for per in pd.period_range('2023Q3','2026Q4',freq='Q'):
    a=per.start_time; k=np.searchsorted(D,np.datetime64(a)); tr=x.di<k-hold-3; te=(x.Date>=a)&(x.Date<=per.end_time)
    if te.sum()==0 or tr.sum()<5000: continue
    for m in('hit','ret'):
        y=h[tr].astype(int) if m=='hit' else t.ret[tr]
        M=lgb.train(dict(objective='binary' if m=='hit' else 'regression',learning_rate=.03,num_leaves=15,min_data_in_leaf=200,feature_fraction=.4,bagging_fraction=.7,bagging_freq=1,lambda_l2=20,verbose=-1,num_threads=2,seed=1),lgb.Dataset(x.loc[tr,F],y),200)
        P.setdefault(m,[]).append(pd.Series(M.predict(x.loc[te,F]),index=x.index[te]))
P={k:pd.concat(v) for k,v in P.items()}
if P:
  print('  学習開始後の最初の評価日',x.Date.loc[P['hit'].index].min().date())
  P['規則:値動き最大']=x.sd20.loc[P['hit'].index]; P['規則:急騰mx60最大']=x.mx60.loc[P['hit'].index]; P['規則:60日上昇率最大']=x.r60.loc[P['hit'].index]; P['規則:出来高急増']=x.vr.loc[P['hit'].index]
  for lab,lo,hi in(('設定用23-24','2023','2025'),('確認用25-26','2025','2027')):
    for k,sc in P.items():
        d=x.Date.loc[sc.index]; sc=sc[(d>=lo)&(d<hi)]; 
        if not len(sc): continue
        ix=rk(k,sc); ix=ix[ix<=3].index
        for nm in('+50/-10','+50/-20') if k in('hit','ret') else ('+50/-10',):
            q=R[nm].loc[ix]; r=q.ret; w=r.groupby(x.Date.loc[ix]).mean(); print(f"  {lab} {k:12s}{nm} n={len(r):3d} +50%達成={(r>.45).mean()*100:4.1f}% 勝率={(r>0).mean()*100:3.0f}% 平均={r.mean()*100:+5.2f}% 最悪={r.min()*100:.0f}%")
  print('--- 診断'); rng=np.random.default_rng(0); al=P['hit'].index; dd=x.Date.loc[al]
  for lab,lo,hi in(('23-24','2023','2025'),('25-26','2025','2027')):
    m=(dd>=lo)&(dd<hi); a=al[m]; print(f' {lab} 全候補の平均(-10%) {t.ret.loc[a].groupby(dd[m]).mean().mean()*100:+.2f}% 勝率{(t.ret.loc[a]>0).mean()*100:.0f}%')
    for k in('hit','ret'):
      sc=P[k].loc[a]; ix=rk(k,sc); ix=ix[ix<=3].index; r=t.ret.loc[ix]; cd=x.Code.loc[ix]; pc=r.groupby(cd).mean(); half=r.groupby(x.Date.loc[ix].dt.to_period('Q')).mean()*100
      print(f'   {k}: 銘柄の種類{cd.nunique()} 銘柄ごとに均した勝率{(pc>0).mean()*100:.0f}% 平均{pc.mean()*100:+.1f}% 上位5銘柄を除く平均{r[~cd.isin(r.groupby(cd).sum().nlargest(5).index)].mean()*100:+.1f}% 四半期別',half.round(1).to_dict().values(), '-10.5%超の損失',int((r<-.105).sum()))
    sc=P['hit'].loc[a]
    for q in(.99,.997,.999,.9997):
      z=sc[sc>=sc.quantile(q)].index; print(f'   予測上位{(1-q)*100:.2f}% n={len(z)} 銘柄{x.Code.loc[z].nunique()} +50%達成{h.loc[z].mean()*100:.0f}% 勝率{(t.ret.loc[z]>0).mean()*100:.0f}% 平均{t.ret.loc[z].mean()*100:+.1f}%')
