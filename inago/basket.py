"""かご売買: 地合い条件が出た日の引けで K 銘柄を選び翌寄付で等金額買い。
かごの損益(引け)が +tp 以上 or -sl 以下 or hold日 で翌寄付に全売り。決済後は条件が続いていれば再度入る。"""
import sys; sys.path.insert(0,'inago')
import numpy as np, pandas as pd
class P:
    def __init__(s,path,lo,hi):
        c=['Date','Code','C','AdjO','AdjH','AdjL','AdjC','LL','UL','vol_ma20','sd20','r1','r5','r20','d25','mx20','age','hh60','hh250','mk_br','mk_d25','mk_r1']
        b=pd.read_parquet(path,columns=c+(['jump'] if 'ypanel' in path else []),filters=[("Date","<=",pd.Timestamp(hi))]).sort_values(['Code','Date']).reset_index(drop=True)
        b['jump']=0 if 'jump' not in b else b.groupby('Code').r1.transform(lambda x:(x.abs()>.45).astype(int).rolling(61,min_periods=1).max())  # 過去61日のみ(未来を見ない)
        rng=np.random.default_rng(0); [b.__setitem__(f'rnd{q}',rng.random(len(b))) for q in range(12)]
        b['mx60']=b.groupby('Code').r1.transform(lambda x:x.rolling(60,min_periods=5).max())
        s.b=b; s.days=np.sort(b.Date.unique()); s.lo=pd.Timestamp(lo)
        s.M=b.drop_duplicates('Date').set_index('Date').sort_index()[['mk_br','mk_d25','mk_r1']]
        s.by=dict(list(b.groupby('Date',sort=False).indices.items()))
        b['di']=np.searchsorted(s.days,b.Date.values); s.cod=dict(b.groupby('Code').indices)
        s.O,s.C,s.L,s.H,s.di=b.AdjO.values,b.AdjC.values,b.AdjL.values,b.AdjH.values,b.di.values
        s.LLk=((b.LL==1)&(b.AdjO==b.AdjL)&(b.AdjH==b.AdjL)).values; s.ULk=((b.UL==1)&(b.AdjO==b.AdjL)&(b.AdjH==b.AdjL)).values
    def path(s,i,n):                       # 行iの翌日から n 日分の (O,C) を暦日で揃える
        cd=s.b.Code.values[i]; o=np.full(n,np.nan); c=np.full(n,np.nan); d0=s.di[i]; j=i+1; lk=np.zeros(n,bool)
        while j<len(s.O) and s.b.Code.values[j]==cd and s.di[j]-d0-1<n:
            z=s.di[j]-d0-1; o[z]=s.O[j]; c[z]=s.C[j]; lk[z]=s.LLk[j]; j+=1
        return o,c,lk
    def run(s,trig,flt,key,K=10,tp=.10,sl=.08,hold=20,cost=.004,liq=2e8,asc=False):
        out=[]; k=0; b=s.b; T=trig(s.M); code=b.Code.values
        while k<len(s.days)-2:
            d=pd.Timestamp(s.days[k])
            if d<s.lo or not bool(T.get(d,False)): k+=1; continue
            x=b.iloc[s.by[d]]; x=x[(x.vol_ma20>liq)&(x.C>=100)&(x.jump==0)&(x.age>60)&(x.LL==0 if False else True)]; x=x[flt(x)].sort_values(key,ascending=asc).head(K*2)
            Os,Cs,Ls=[],[],[]; names=[]
            for i in x.index:
                if i+1>=len(s.O) or code[i+1]!=code[i] or s.ULk[i+1] or s.LLk[i+1] or s.di[i+1]!=s.di[i]+1: continue
                o,c,l=s.path(i,hold+8); Os.append(o); Cs.append(c); Ls.append(l); names.append(code[i])
                if len(names)==K: break
            if len(names)<max(3,K//2): k+=1; continue
            Os,Cs,Ls=map(np.array,(Os,Cs,Ls)); e=Os[:,:1]; Cf=pd.DataFrame(Cs).ffill(axis=1).values; pnl=np.nanmean(Cf/e-1,axis=0); ex=None
            for h in range(hold):
                if pnl[h]>=tp or pnl[h]<=-sl or h==hold-1: ex=h+1; break
            if k+ex+1>=len(s.days): break
            r=[]
            for q in range(len(names)):    # 翌寄付で売り。張り付き/売買停止なら次に寄る日
                z=ex
                while z<Os.shape[1] and (np.isnan(Os[q,z]) or Ls[q,z]): z+=1
                px=Os[q,z] if z<Os.shape[1] else Cf[q,-1]; r.append(px/e[q,0]-1)
            r=np.array(r); out.append(dict(Date=d,exit=s.days[k+ex+1],h=ex,ret=r.mean()-cost,n=len(r),iw=(r>0).mean(),names=','.join(n[:4] for n in names),mn=pnl[:ex].min())); k=k+ex+1
        return pd.DataFrame(out)
def run2(s,trig,flt,key,K=10,tp=.10,sl=.08,hold=20,cost=.004,liq=2e8,asc=False,nsl=.10,ntp=9.,days=1,step=0.):
    """銘柄別逆指値 nsl・銘柄別利確 ntp・分割(days 日に分けて買う。2回目以降は条件継続 or かごが含み損のときのみ)。成績=投入予定額全体に対する損益(未投入分は現金)"""
    out=[]; k=0; b=s.b; T=trig(s.M); code=b.Code.values
    while k<len(s.days)-2:
        d=pd.Timestamp(s.days[k])
        if d<s.lo or not bool(T.get(d,False)): k+=1; continue
        V=np.zeros(hold+days+12); live=[]; done=0.; inv=0.; nmv=[]; ex=None; pos=[]; kk=k; held=set(); buys=0; pnl=0.; path=[]
        cur=k; peakloss=0
        while cur<len(s.days)-1:
            day=cur+1                                         # 取引日(寄付→引け)
            # --- 寄付: 新規買い
            sigd=pd.Timestamp(s.days[cur])
            if ex is None and buys<days and (buys==0 or bool(T.get(sigd,False))):
                x=b.iloc[s.by[sigd]]; x=x[(x.vol_ma20>liq)&(x.C>=100)&(x.jump==0)&(x.age>60)]; x=x[flt(x)&~x.Code.isin(held)].sort_values(key,ascending=asc).head(K*2); c=0
                for i in x.index:
                    if i+1>=len(s.O) or code[i+1]!=code[i] or s.ULk[i+1] or s.di[i+1]!=day: continue
                    pos.append(dict(i=i+1,e=s.O[i+1],w=1/(K*days),st='open',new=True,cd=code[i])); held.add(code[i]); c+=1
                    if c==K: break
                if c==0 and buys==0: break
                buys+=1
            tot=0.; alive=0
            for p in pos:
                if p['st']!='open': tot+=p['r']*p['w']; continue
                i=p['i']
                if i>=len(s.O) or code[i]!=p['cd']: p['st']='x'; p['r']=s.C[i-1]/p['e']-1-cost; tot+=p['r']*p['w']; continue
                if s.di[i]>day: tot+=p.get('m',0)*p['w']; alive+=1; continue
                o,l,h,c=s.O[i],s.L[i],s.H[i],s.C[i]; stp=p['e']*(1-nsl); tgt=p['e']*(1+ntp); r=None
                if not s.LLk[i]:
                    if not p['new']:
                        if ex is not None or o<=stp or o>=tgt: r=o
                    if r is None and l<=stp: r=stp
                    if r is None and h>=tgt: r=tgt
                p['new']=False
                if r is not None: p['st']='x'; p['r']=r/p['e']-1-cost; tot+=p['r']*p['w']
                else: p['m']=c/p['e']-1-cost; tot+=p['m']*p['w']; alive+=1; p['i']=i+1
            path.append(tot); cur+=1
            if alive==0 and (ex is not None or buys>=days or True): break
            if ex is None and (tot>=tp or tot<=-sl or len(path)>=hold): ex=len(path)
            if len(path)>hold+40: break
        if len(pos)==0: k+=1; continue
        out.append(dict(Date=d,h=len(path),ret=path[-1],n=len(pos),mn=min(path),tr=[p.get('r',p.get('m')) for p in pos],names=','.join(p['cd'][:4] for p in pos))); k=cur
    return pd.DataFrame(out)
def st(t):
    if len(t)==0: return 'n=0'
    r=t.ret*100; return f"回={len(t):3d} 勝率={(r>0).mean()*100:3.0f}% 平均={r.mean():+5.1f} W={r[r>0].mean():+5.1f} L={r[r<=0].mean():+5.1f} 最悪={r.min():6.1f} <-10%:{(r<-10).sum()} 日数={t.h.mean():.0f}"
TR={'br<.10':lambda M:M.mk_br<.10,'br<.05':lambda M:M.mk_br<.05,'br<.15':lambda M:M.mk_br<.15,'d25<-.08':lambda M:M.mk_d25<-.08,'d25<-.10':lambda M:M.mk_d25<-.10,'d25<-.12':lambda M:M.mk_d25<-.12,'r1<-.04':lambda M:M.mk_r1<-.04}
SEL={'元急騰':(lambda x:(x.mx60>.12)&(x.d25<-.15),'mx60',False),'高ボラ':(lambda x:x.d25<-.10,'sd20',False),'乖離深':(lambda x:x.d25<-.15,'d25',True),'元急騰&年高値近':(lambda x:(x.mx60>.12)&(x.hh250>-.4)&(x.d25<-.10),'mx60',False)}
