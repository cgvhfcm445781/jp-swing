import e7; from e7 import *
def stress(r,bad,loss=-.12):   # かご10銘柄のうち bad 銘柄が上場廃止組で -12% になったと仮定
    n=r.n.values; return pd.DataFrame(dict(ret=(r.ret*(n-bad)+loss*bad)/n,h=r.h,Date=r.Date))
if __name__=='__main__':
    e7.y=y=P('data/ypanel.parquet','2005-06-01','2021-12-31'); j=P('data/panel.parquet','2022-03-01','2026-12-29')
    r=go({},y); q=go({},j); A=pd.concat([r,q],ignore_index=True); A.to_pickle('data/base.pkl')
    print('修正後 Yahoo2005-21',st(r)); print('修正後 JQ2022-26  ',st(q)); print('合計',st(A)); print(A[['Date','h','ret','mn','n']].round(3).to_string())
    tr=np.concatenate(A.tr.values); print(f"個別 {len(tr)}件 勝率{(tr>0).mean()*100:.0f}% 平均{tr.mean()*100:+.1f} 最悪{tr.min()*100:.1f} <-10.5%:{(tr<-.105).sum()}件")
    for d in({'th':.04},{'th':.06},{'th':.07},{'K':5},{'K':20},{'ntp':.15},{'ntp':.3},{'nsl':.08},{'liq':1e8},{'liq':5e8},{'liq':1e9},{'cost':.01}): print('周辺',d,st(pd.concat([go(d,y),go(d,j)])))
    R=[pd.concat([go({'key':f'rnd{k}','mx':-1},y),go({'key':f'rnd{k}','mx':-1},j)]) for k in range(12)]
    print('無作為に急落株10銘柄(12回平均): 勝率%.0f%% 平均%+.1f%% 最悪(中央値)%.1f%%'%(np.mean([(x.ret>0).mean() for x in R])*100,np.mean([x.ret.mean() for x in R])*100,np.median([x.ret.min() for x in R])*100))
    for k in(1,2,3): print(f'廃止銘柄が{k}/10混入と仮定(2021以前)',st(pd.concat([stress(r,k),q[['ret','h','Date']]])))
    x=A.ret.values; g=np.random.default_rng(1); 
    for yrs in(5,10): 
        N=np.maximum(1,g.poisson(len(x)/21.5*yrs,10000)); S=[g.choice(x,n) for n in N]; w=np.array([(s>0).mean() for s in S]); m=np.array([s.mean() for s in S]); print(f'MC{yrs}年: 勝率70%以上の確率{(w>=.7).mean()*100:.0f}% 平均プラス{(m>0).mean()*100:.0f}% 平均+3%以上{(m>=.03).mean()*100:.0f}%')
    n=len(x);k=(x>0).sum();z=1.96;p=k/n;c=(p+z*z/2/n)/(1+z*z/n);h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n);print(f'勝率の95%信頼区間 {(c-h)*100:.0f}〜{(c+h)*100:.0f}%')
