"""逆指値の使い方の比較（候補ルール）。引数: データ名。約定は窓開けなら寄付値、同日に両方到達なら損切り優先"""
import sys;sys.path.insert(0,"research_trend")
from crash import *
@njit(cache=True)
def sim2(O,H,L,C,V,ti,si,sl,atr,tp,hold,trail,be,soft,buy,nb):
    """atr>0:損切幅=atr×日次変動率(3-9.5%に制限) trail:最高値から be:終値+be到達で買値へ soft:終値-soft以下で翌寄付売り buy:1=シグナル日高値超えの逆指値買い(nb日有効)"""
    n=len(ti);R=np.full(n,np.nan);T=len(O)
    for i in range(n):
        s=si[i];t=ti[i];e=t+1;ep=0.
        if buy:
            tr=H[t,s];e=-1
            for j in range(t+1,min(t+1+nb,T)):
                if H[j,s]>tr:e=j;ep=max(O[j,s],tr);break
            if e<0:continue
        elif e<T:ep=O[e,s]
        if e>=T or not ep>0:continue
        w=sl
        if atr>0:w=min(.095,max(.03,atr*V[t,s]))
        stop=ep*(1-w);hi=ep;last=ep;done=False
        for j in range(e,min(e+hold,T)):
            if not O[j,s]>0:continue
            if j>e and O[j,s]<=stop:R[i]=O[j,s]/ep-1;done=True;break
            if j>e and O[j,s]>=ep*(1+tp):R[i]=O[j,s]/ep-1;done=True;break
            if L[j,s]<=stop:R[i]=stop/ep-1;done=True;break
            if H[j,s]>=ep*(1+tp):R[i]=tp;done=True;break
            last=C[j,s];hi=max(hi,H[j,s])
            if last<=ep*(1-soft) or j==e+hold-1:
                q=j+1
                while q<T and not O[q,s]>0:q+=1
                if q<T:R[i]=O[q,s]/ep-1;done=True
                break
            if trail>0:stop=max(stop,hi*(1-trail))
            if last>=ep*(1+be):stop=max(stop,ep)
        if not done and e+hold<T:R[i]=last/ep-1
    return R-COST
D=dict(sl=.095,atr=0.,tp=.12,hold=20,trail=0.,be=9.,soft=9.,buy=0,nb=1)
VAR={"現行 -9.5%":{},"損切り -3%":dict(sl=.03),"損切り -5%":dict(sl=.05),"損切り -7%":dict(sl=.07),"損切り -15%":dict(sl=.15),"損切りなし":dict(sl=.99),
"変動率×2":dict(atr=2.),"変動率×3":dict(atr=3.),"+4%で買値へ":dict(be=.04),"+6%で買値へ":dict(be=.06),"+8%で買値へ":dict(be=.08),
"追随 高値-6%":dict(trail=.06),"追随 高値-9.5%":dict(trail=.095),"追随-9.5% 利確なし":dict(trail=.095,tp=9.,hold=40),"追随-6% 利確なし":dict(trail=.06,tp=9.,hold=40),
"終値-4%で翌朝売り":dict(soft=.04),"終値-6%で翌朝売り":dict(soft=.06),"逆指値買い 1日":dict(buy=1),"逆指値買い 3日":dict(buy=1,nb=3),"逆指値買い3日+損切-7%":dict(buy=1,nb=3,sl=.07)}
if __name__=="__main__":
    g=sys.argv[1];d=pd.read_parquet({"JPYF":"data/yf_clean.parquet","JP0":"data/wc_JP0.parquet","JQ":"data/jq_all.parquet"}[g])
    n=d.groupby("date").ticker.size();d=d[d.date.isin(n[(n>=60)&(n>n.rolling(250,min_periods=1).median()*.5)].index)]
    v=d.groupby("ticker").value.transform(lambda x:x.rolling(20,min_periods=15).mean());rk=v.groupby(d.date).rank(ascending=False);d=d[d.ticker.isin(d.ticker[(rk<=600)&(v>3e8)].unique())]
    M=mats(d);F=build(M,sec,400,3e8);m=F["m"];a=[M[c].values.astype(float) for c in("open","high","low","close")];o=[]
    for nm,b in(("候補",.05),("緩和",.10)):
        s=pick(F,F["rk120"]>.8,-F["d25"],10,days=first(((m.b25min.rolling(5).min()<b)&(m.adv>.80)&(m.m1>.01)).fillna(False).values,10))
        for k,x in VAR.items():
            p={**D,**x};r=sim2(*a,F["vol20"].values.astype(float),s.ti.values.astype(np.int64),s.si.values.astype(np.int64),*[p[z] for z in("sl","atr","tp","hold","trail","be","soft","buy","nb")])
            o.append(pd.DataFrame(dict(set=nm,var=k,g=g,date=M["close"].index[s.ti],ret=r)))
    pd.concat(o).to_parquet(f"data/stops_{g}.parquet")
