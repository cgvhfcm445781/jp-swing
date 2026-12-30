"""条件の積み上げ × 買い方 × 出口。業績は J-Quants(2022-)のみ"""
import sys; sys.path.insert(0,'inago'); from cup import *
import glob
w=sys.argv[1]; d=pd.read_parquet(f'data/cup_{w}.parquet')
s=S(lo='2006-01',hi='2021-12-31',path='data/ypanel.parquet') if w=='y' else S(lo='2022-09',hi='2026-12-29')
D=np.sort(s.b.Date.unique()); d['left']=len(D)-1-np.searchsorted(D,d.Date.values)
T={'形だけ':d.depth>0,
 '①教科書(深さ12-35%,縁±7%,事前上昇30%+)':d.depth.between(.12,.35)&d.rim.between(.93,1.07)&(d.prior>.3)&(d.hdep<.12)&(d.cuplen>=30)}
T['②①+出来高1.5倍+強い引け']=T['①教科書(深さ12-35%,縁±7%,事前上昇30%+)']&(d.bkvol>1.5)&(d.vr>1.4)&(d.clv>.6)
T['③②+年高値圏+強い銘柄']=T['②①+出来高1.5倍+強い引け']&(d.hh250>-.05)&(d.rs120>.7)
T['④③+地合い良']=T['③②+年高値圏+強い銘柄']&(d.mk60>.03)&(d.mk_br>.5)
T['⑤①+低変動(sd<1.8%)+地合い良']=T['①教科書(深さ12-35%,縁±7%,事前上昇30%+)']&(d.sd20<.018)&(d.mk60>.03)&(d.mk_br>.5)
if w=='j':
    f=pd.concat([pd.read_csv(x,dtype={'Code':str},usecols=['DiscDate','Code','CurPerType','Sales','OP','FOP','NxFOP'],low_memory=False) for x in sorted(glob.glob('data/bulk/fins/*.gz'))]); f['Date']=pd.to_datetime(f.DiscDate).astype('datetime64[ns]')
    for c in['Sales','OP','FOP','NxFOP']: f[c]=pd.to_numeric(f[c],errors='coerce')
    f=f.sort_values(['Code','Date']).reset_index(drop=True); f['fo']=f.FOP.fillna(f.NxFOP); f['rev']=f.fo/f.groupby('Code').fo.shift()-1
    q=f[f.OP.notna()]; g=q.groupby(['Code','CurPerType']); q=q.assign(yo=np.where(g.OP.shift()>0,q.OP/g.OP.shift()-1,np.nan),ys=q.Sales/g.Sales.shift()-1)
    x=pd.merge_asof(d.reset_index().sort_values('Date'),q[['Code','Date','yo','ys']].sort_values('Date'),on='Date',by='Code').set_index('index').reindex(d.index)
    rv=f[(f.rev>.03)&(f.fo>0)][['Code','Date']].assign(rd=lambda z:z.Date).sort_values('Date'); z=pd.merge_asof(d.reset_index().sort_values('Date'),rv,on='Date',by='Code').set_index('index').reindex(d.index)
    T['⑥①+営業益25%増・増収10%']=T['①教科書(深さ12-35%,縁±7%,事前上昇30%+)']&(x.yo>.25)&(x.ys>.1)
    T['⑦④+営業益25%増・増収10%']=T['④③+地合い良']&(x.yo>.25)&(x.ys>.1)
    T['⑧①+60日内に上方修正']=T['①教科書(深さ12-35%,縁±7%,事前上昇30%+)']&((z.Date-z.rd).dt.days<=60)
E={'翌寄付':dict(entry=0),'縁まで押し目指値':None}
X={'+5/-10 h20':dict(tp=.05,hold=20),'+3%引け h10':dict(ctp=.03,hold=10),'+20/-10 h60':dict(tp=.2,hold=60),'+20/-7 h60':dict(tp=.2,sl=.07,hold=60),'+50/-10 h120':dict(tp=.5,hold=120)}
P=[('2006-13','2006','2014'),('2014-21','2014','2022')] if w=='y' else [('2022-24','2022','2025'),('2025-26','2025','2027')]
brk=d.brk.reindex(s.b.index).values
for tn,m in T.items():
    mm=np.zeros(len(s.b),bool); mm[d.index[m.fillna(False)]]=True
    for en in E:
        for xn,k in X.items():
            if en=='翌寄付': t=s.run(mm,**k)
            else:   # 指値=右縁の水準(銘柄ごとに異なる)を brk の段階別に近似: 終値*(1-brk) を0.5%刻み
                pt=[]; lv=np.round(np.clip(brk,0,.15)/.005)*.005
                for v in np.unique(lv[mm]):
                    if v>0: pt.append(s.run(mm&(lv==v),entry=2,lim=-v,**k))
                t=pd.concat(pt) if pt else pd.DataFrame(columns=['i','Date','ret'])
            if not len(t): continue
            t=t[d.left.loc[t.i].values>=k['hold']+2]
            print(f"{tn}|{en}|{xn}|"+'|'.join((lambda u:f"{p} n{len(u)} {(u.ret>0).mean()*100:.0f}% {u.ret.mean()*100:+.1f}")(t[(t.Date>=a)&(t.Date<b)]) for p,a,b in P))
