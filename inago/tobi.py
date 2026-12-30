"""Threads投稿の主張を検証: ①急騰後に忘れられた銘柄 ②カップウィズハンドル ③投稿銘柄のその後"""
import sys; sys.path.insert(0,'inago')
import numpy as np, pandas as pd
from sim import S, stat
def feat(b):
    g=lambda s:s.groupby(b.Code,sort=False); C=b.AdjC; H=b.AdjH
    b['v20']=g(b.Va).transform(lambda x:x.rolling(20,min_periods=10).mean())
    b['run']=C/g(C).transform(lambda x:x.rolling(40,min_periods=20).min())-1            # 40日安値からの上昇率
    b['run250']=g(b.run).transform(lambda x:x.shift(40).rolling(210,min_periods=20).max())  # 40〜250日前に大相場
    b['run40']=g(b.run).transform(lambda x:x.rolling(40,min_periods=20).max())
    b['dd']=C/g(H).transform(lambda x:x.rolling(250,min_periods=60).max())-1
    b['dry']=b.v20/g(b.v20).transform(lambda x:x.rolling(250,min_periods=60).max())
    # カップ: 120〜30日前の高値(左縁)→間に15-50%の谷→直近10日で縁の-15%以内、取っ手=直近10日の下げ3-15%で出来高減、当日上放れ
    b['rim']=g(H).transform(lambda x:x.shift(30).rolling(100,min_periods=60).max()); b['low']=g(b.AdjL).transform(lambda x:x.shift(10).rolling(50,min_periods=30).min())
    b['hh10']=g(H).transform(lambda x:x.shift().rolling(10).max()); b['ll10']=g(b.AdjL).transform(lambda x:x.shift().rolling(10).min())
    return b
R={'忘れた頃(静かなうちに)':lambda b:(b.run250>1)&(b.dd<-.4)&(b.dry<.1)&(b.run40<.25),
 '忘れた頃+上向き(25日線上)':lambda b:(b.run250>1)&(b.dd<-.4)&(b.dry<.1)&(b.run40<.4)&(b.d25>0)&(b.d25<.1),
 '忘れた頃+再点火(出来高3倍,+5%)':lambda b:(b.run250>1)&(b.dd<-.4)&(b.vr>3)&(b.r1>.05)&(b.r1<.2)&(b.dry<.3),
 'カップウィズハンドル上放れ':lambda b:((b.low/b.rim-1).between(-.5,-.15))&((b.hh10/b.rim-1).between(-.1,.1))&((b.ll10/b.hh10-1).between(-.15,-.03))&(b.AdjC>b.hh10)&(b.vr>1.5)}
X={'20日+50/-10':dict(tp=.5,hold=20),'60日+50/-10':dict(tp=.5,hold=60),'120日+50/-10':dict(tp=.5,hold=120),'10日 終値+3%売':dict(ctp=.03,hold=10)}
if __name__=='__main__':
    if sys.argv[1]=='y': s=S(lo='2006-01',hi='2021-12-31',path='data/ypanel.parquet'); per=[('2006-21','2006','2021-07')]
    else: s=S(hi='2026-12-29'); per=[('2022-24','2022-09','2025'),('2025-26','2025','2026-07')]
    b=feat(s.b); base=(b.C>=100)&(b.v20>3e7)&(b.lockU==0)&(b.age>250)
    if sys.argv[1]=='y': base&=b.groupby('Code').r1.transform(lambda x:(x.abs()>.45).astype(int).rolling(250,min_periods=1).max())==0
    wk=b.Date.dt.year*100+b.Date.dt.isocalendar().week.astype(int)
    for n,f in {'(比較)全銘柄':lambda b:b.C>0,**R}.items():
        m=base&f(b)&(b.Date>=per[0][1]); q=pd.DataFrame(dict(c=b.Code,w=wk))[m]; first=~q.duplicated(); m=m&pd.Series(first,index=q.index).reindex(b.index,fill_value=False)   # 1銘柄 週1回
        for xn,k in X.items():
            t=s.run(m,**k)
            for p,lo,hi in per:
                u=t[(t.Date>=lo)&(t.Date<hi)]
                print(f"{p} {n:20s}{xn:12s} n={len(u):6d} +50%到達={(u.ret>.45).mean()*100:4.1f}% 勝率={(u.ret>0).mean()*100:3.0f}% 平均={u.ret.mean()*100:+5.2f}% 日平均={u.groupby('Date').ret.mean().mean()*100:+5.2f}%")
    if sys.argv[1]=='j':
        A="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
        for sc,cd,nm in(('DThTUOVkkKr','78590','アルメディオ(仕込んだ)'),('DVZuMfeEndL','66130','QDレーザー(大化け?)'),('DXx0WBiEh41','65220','アスタリスク(忘れた頃)'),('DTWodUFEsRx','31030','ユニチカ(利確済み)')):
            v=0
            for c in sc: v=v*64+A.index(c)
            ts=pd.Timestamp((v>>23)+1314220021721,unit='ms')+pd.Timedelta(hours=9); d=ts.normalize()+pd.Timedelta(days=0)
            x=b[(b.Code==cd)].reset_index(drop=True); pre=x[x.Date<=d]; z=x[x.Date>d]
            if not len(z): print(nm,ts,'データなし'); continue
            e=z.AdjO.iloc[0]; f=lambda k:(z.AdjC.iloc[min(k,len(z)-1)]/e-1)*100; lo=z.AdjL[:60].min()/e-1; st=np.flatnonzero(z.AdjL.values<=e*.9); tg=np.flatnonzero(z.AdjH.values>=e*1.5)
            print(f"{nm} 投稿{ts:%Y-%m-%d %H:%M} 直前60日{pre.r60.iloc[-1]*100:+.0f}% 翌日寄付{e:.0f}→ 20日{f(19):+.0f}% 60日{f(59):+.0f}% 直近{f(9999):+.0f}% | 60日内 最大{(z.AdjH[:60].max()/e-1)*100:+.0f}% 最小{lo*100:+.0f}% | -10%到達:{st[0]+1 if len(st) else 'なし'}日目 +50%到達:{tg[0]+1 if len(tg) else 'なし'}日目")
