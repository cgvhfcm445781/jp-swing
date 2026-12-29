"""買い/空売り共通シミュレータ。約定不能(値幅制限張り付き)を考慮。損切り優先。
entry 0:翌寄付 1:当日引け 2:翌日指値(終値*(1+lim)、割り込みで約定) 3:翌日逆指値買い(終値*(1+lim)以上で約定)
exit: tp(指値) sl(逆指値) ctp(終値で到達→翌寄付) hold(建てた日を0日目として hold日目の引け。eo=1なら翌寄付)"""
import numpy as np, pandas as pd
from numba import njit, prange
@njit(parallel=True)
def core(code,O,H,L,C,lu,ld,sig,side,entry,lim,tp,sl,ctp,hold,eo):
    n=len(sig); R=np.full(n,np.nan); X=np.zeros(n,np.int32); N=len(C)
    for k in prange(n):
        i=sig[k]; cd=code[i]; e=np.nan; intr=False
        if entry==1:
            if (side>0 and lu[i]==2) or (side<0 and ld[i]==2) or lu[i]==1 or ld[i]==1: continue
            e=C[i]; j0=i+1; h0=1
        else:
            j0=i+1; h0=0
            if j0>=N or code[j0]!=cd or not(O[j0]>0): continue
            if lu[j0]==1 or ld[j0]==1: continue                       # 終日一本値の張り付き
            if entry==0: e=O[j0]
            else:
                p=C[i]*(1+lim)
                if entry==2:
                    if side>0:
                        if O[j0]<=p: e=O[j0]
                        elif L[j0]<p: e=p; intr=True
                        else: continue
                    else:
                        if O[j0]>=p: e=O[j0]
                        elif H[j0]>p: e=p; intr=True
                        else: continue
                else:
                    if O[j0]>=p: e=O[j0]
                    elif H[j0]>=p: e=p; intr=True
                    else: continue
        st=e*(1-side*sl); tg=e*(1+side*tp); out=np.nan; last=e; force=False
        h=h0; j=j0
        while True:
            if j>=N or code[j]!=cd: out=last; X[k]=h; break
            if not(C[j]>0): j+=1; h+=1; continue
            stuck=(ld[j]==1 if side>0 else lu[j]==1)                   # 決済方向に売買不能
            if not stuck:
                if h>0 or entry==1:
                    if force: out=O[j]; X[k]=h; break
                    if side*(O[j]-st)<=0 or side*(O[j]-tg)>=0: out=O[j]; X[k]=h; break
                adv=L[j] if side>0 else H[j]; fav=H[j] if side>0 else L[j]
                if side*(adv-st)<=0 and not (h==0 and entry==3 and intr and False): out=st; X[k]=h; break
                if side*(fav-tg)>=0 and not intr: out=tg; X[k]=h; break
                intr=False
                clk=(ld[j]>=2 if side>0 else lu[j]>=2)                 # 引け張り付きで引け決済不能
                if h>=hold and eo==0 and not clk: out=C[j]; X[k]=h; break
                if h>=hold or side*(C[j]/e-1)>=ctp: force=True
            last=C[j]; j+=1; h+=1
        R[k]=side*(out/e-1)
    return R,X
class S:
    def __init__(s,lo="2022-01",hi="2024-12-31",path="data/panel.parquet",cols=None):
        b=pd.read_parquet(path,columns=cols,filters=[("Date","<=",pd.Timestamp(hi))]); s.b=b   # hi より後は読み込みもしない
        s.lo=pd.Timestamp(lo+"-01" if len(lo)==7 else lo); s.code=b.Code.astype("category").cat.codes.values.astype(np.int64)
        s.p=[b[c].values.astype(np.float64) for c in("AdjO","AdjH","AdjL","AdjC")]; O,H,L,C=b.O.values,b.H.values,b.L.values,b.C.values
        up,dn=(b.UL.values==1),(b.LL.values==1)
        s.lu=np.where(up&(O==H)&(L==H),1,np.where(up&(C>=H),2,0)).astype(np.int64); s.ld=np.where(dn&(O==L)&(L==H),1,np.where(dn&(C<=L),2,0)).astype(np.int64)
        s.dt=b.Date.values
    def run(s,m,side=1,entry=0,lim=0.,tp=9.,sl=.1,ctp=9.,hold=5,eo=0,cost=.003):
        sig=np.flatnonzero(np.asarray(m)&(s.dt>=np.datetime64(s.lo))&(s.b.C.values>0))
        R,X=core(s.code,*s.p,s.lu,s.ld,sig,side,entry,lim,tp,sl,ctp,hold,eo)
        ok=~np.isnan(R); return pd.DataFrame(dict(i=sig[ok],Date=s.dt[sig[ok]],ret=R[ok]-cost,h=X[ok]))
def stat(t):
    if not len(t): return "n=0"
    r=t.ret*100; dm=t.groupby("Date").ret.mean(); wk=t.Date.dt.strftime("%G%V").nunique()
    return f"n={len(t):5d} 週={wk:3d} win={(r>0).mean()*100:3.0f}% avg={r.mean():+6.2f} W={r[r>0].mean():+5.1f} L={r[r<=0].mean():+5.1f} worst={r.min():6.1f} 日平均={dm.mean()*100:+.2f}"
