"""業種急落→業種反発（業種テーマの反転初動）。旧研究402銘柄 / 未使用銘柄 / 全体 で別々に評価"""
from explore1 import *;sys.path.insert(0,"src");from universe import TICKERS
def secrule(M,F,sd,sr,d25,minn=8,uni=None,k=3):
    U=F["U2"] ;C=M["close"];s=pd.Series(sec).reindex(C.columns);uni=np.ones(C.shape[1],bool) if uni is None else uni
    D=F["d25"].where(U);R=F["r1"].where(U);sg=[]
    A=np.full(C.shape,np.nan);B=A.copy()
    for x in s.dropna().unique():
        j=np.where(s.values==x)[0];dd=D.values[:,j];n=np.isfinite(dd).sum(1);ok=n>=minn
        md=np.full(len(C),np.nan);mr=md.copy();md[ok]=np.nanmedian(dd[ok],1);mr[ok]=np.nanmedian(R.values[:,j][ok],1);A[:,j]=md[:,None];B[:,j]=mr[:,None]
    mk=U.values&(A<sd)&(B>sr)&(F["d25"].values<d25)&uni[None,:]
    G=dict(F,U=pd.DataFrame(True,C.index,C.columns));return pick(G,pd.DataFrame(mk,C.index,C.columns),-F["d25"],k)
def close_exit(M,s,tp,sl,h):return run(M,s,sl=sl,tp=tp,hold=h,limit=0)
if __name__=="__main__":
    M,F=cached("2005-01-01","2026-12-29","w"+sys.argv[1],top=900) if False else pickle.load(open("data/cache_all.pkl","rb"))
    old=np.isin(M["close"].columns,TICKERS);rows=[]
    for sd,sr,d25 in((-.08,.03,-.15),(-.10,.03,-.15),(-.10,.03,-.20),(-.12,.03,-.15),(-.10,.02,-.15)):
        for un,u in(("old402",old),("new",~old),("all",None)):
            s=secrule(M,F,sd,sr,d25,uni=u)
            for tp,sl,h in((.03,.095,10),(.05,.095,10),(.05,.075,10),(.08,.095,20)):
                q=close_exit(M,s,tp,sl,h)
                for pn,a,b in(("05-17","2005","2018"),("18-21","2018","2022"),("22-26","2022","2027")):
                    z=q[(q.date>=a)&(q.date<b)];rows.append(dict(sd=sd,sr=sr,d25=d25,uni=un,tp=tp,sl=sl,p=pn,**st(z)))
    X=pd.DataFrame(rows);pd.set_option("display.width",220);X.to_csv("data/sector_wide.csv",index=False)
    print(X[(X.sd==-.10)&(X.sr==.03)&(X.d25==-.15)].round(3).to_string())
    print(X.pivot_table(index=["uni","tp","sl"],columns="p",values=["n","win","mean"]).round(3).to_string())
