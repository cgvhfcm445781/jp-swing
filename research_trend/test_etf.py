"""固定候補(2017年以前のみで決定) → 2018年以降の最終テスト。主候補=A"""
from etf_lib import *
CAND={"A":dict(v=.10,hi=-.02,mo=.08,sl=.08,tp=.15,h=250),"B":dict(v=.10,hi=-.02,mo=0.,sl=.08,tp=.12,h=250),"C":dict(v=.10,hi=-.02,mo=.08,sl=.09,tp=.12,h=250)}
if __name__=="__main__":
    d=pickle.load(open("data/etf_clean.pkl","rb"));d=d[d.date<="2026-12-29"];rows=[];T=[]
    for g in("US","IX","JP"):
        x=d[(d.grp==g)&(d.date>="2016-06-01")];M=mats(x);F=efeat(M);A=(F["age"]>260)&(M["close"].index.values>=np.datetime64("2018-01-01"))[:,None]
        if g=="JP":A&=(M["value"].rolling(20,min_periods=10).median()>1e7)
        for n,c in CAND.items():
            m=A&(F["d200"]>0)&(F["s200"]>0)&(F["v60"]<c["v"])&(F["hi250"]>c["hi"])&(F["r120"]>c["mo"])
            for lab,mm in((n,m),(n+"_無条件",A)):
                q=run(M,sigs(mm),sl=c["sl"],tp=c["tp"],hold=c["h"],limit=1);z=st(q)
                rows.append(dict(g=g,c=lab,**z,o10=(q.ret<-.10).sum(),days=(q.xi-q.ti).mean()));T.append(q.assign(g=g,c=lab))
    pd.set_option("display.width",200);X=pd.DataFrame(rows);print(X.round(3).to_string())
    T=pd.concat(T);T.to_parquet("data/test_etf.parquet");A=T[T.c.isin(list(CAND))]
    print(A.groupby("c").ret.agg(n="size",win=lambda x:(x>0).mean(),mean="mean",worst="min").round(3))
    print(A[A.c=="A"].groupby([A.date.dt.year]).ret.agg(n="size",win=lambda x:(x>0).mean(),mean="mean",worst="min").round(3))
    print(A[(A.c=="A")].sort_values("ret").head(8)[["date","ticker","ret"]].to_string())
