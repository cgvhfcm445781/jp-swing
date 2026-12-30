"""大規模ルール探索。引数 seed 秒数。市場条件1-2個 × 銘柄条件1-2個 × 並べ替え × k × 出口"""
from explore1 import *;from numba import njit;import time
EXS=[(sl,tp,h,l) for sl in(.07,.095) for tp,h,l in((.05,10,0),(.08,20,0),(.12,40,0),(.10,40,1),(.15,60,1),(9.,30,0))]
@njit(cache=True)
def ev(ds,de,okd,si,A,B,ca,cb,sa,sb,R,k,Y,X,per,mon,ns):
    # 期間別: n,win,sum,min,o10,月数,バスケット勝ち,バスケット数,バスケット最小
    S=np.zeros((3,9));S[:,3]=9;S[:,8]=9;last=np.full(ns,-1);lm=np.full(3,-1)
    for d in range(len(ds)):
        if not okd[d]:continue
        p=per[d];bi=np.full(k,-1);bv=np.full(k,-1e18)
        for r in range(ds[d],de[d]):
            if (A[r]-ca)*sa<=0 or (B[r]-cb)*sb<=0 or last[si[r]]>d or not (R[r]==R[r]) or not (Y[r]==Y[r]):continue
            v=R[r]
            if v>bv[k-1]:
                j=k-1
                while j>0 and bv[j-1]<v:bv[j]=bv[j-1];bi[j]=bi[j-1];j-=1
                bv[j]=v;bi[j]=r
        m=0;s=0.
        for j in range(k):
            r=bi[j]
            if r<0:break
            y=Y[r];last[si[r]]=X[r];m+=1;s+=y
            S[p,0]+=1;S[p,1]+=y>0;S[p,2]+=y;S[p,3]=min(S[p,3],y);S[p,4]+=y<-.105
        if m:
            S[p,6]+=s>0;S[p,7]+=1;S[p,8]=min(S[p,8],s/m)
            if lm[p]!=mon[d]:S[p,5]+=1;lm[p]=mon[d]
    return S
def prep():
    M,_=pickle.load(open("data/cache_all.pkl","rb"));D=pd.read_parquet("data/ml.parquet");a=[M[c].values.astype(float) for c in("open","high","low","close")]
    D=D[D.lval>8.5].reset_index(drop=True);t=D.ti.values.astype(np.int64);s=D.si.values.astype(np.int64)
    Y=[];X=[]
    for sl,tp,h,l in EXS:y,x=sim(*a,t,s,sl,tp,0.,h,l);Y.append(y.astype("float32"));X.append(x.astype("int32"))
    np.save("data/sw_Y.npy",np.array(Y));np.save("data/sw_X.npy",np.array(X));D.to_parquet("data/sw.parquet");print(D.shape)
if __name__=="__main__":
    if sys.argv[1]=="prep":prep();sys.exit()
    D=pd.read_parquet("data/sw.parquet");Y=np.load("data/sw_Y.npy",mmap_mode="r");X=np.load("data/sw_X.npy",mmap_mode="r")
    rng=np.random.default_rng(int(sys.argv[1]));T=float(sys.argv[2])
    nd=D.ti.max()+1;cnt=np.bincount(D.ti,minlength=nd);de=cnt.cumsum();ds=de-cnt;first=np.minimum(ds,len(D)-1)
    dts=pd.Series(D.date.values[first]);per=np.where(dts<pd.Timestamp("2018-01-01"),0,np.where(dts<pd.Timestamp("2022-01-01"),1,2));mon=(dts.dt.year*12+dts.dt.month).values
    si=D.si.values.astype(np.int64);SF=[c for c in D if c not in("ti","si","date","ticker") and c[0] not in "xy" and c[:2] not in("m_","g_")];MF=[c for c in D if c[:2] in("m_","g_")]
    disc=per==0;MV={c:D[c].values[first].astype(float) for c in MF};MQ={c:np.nanquantile(v[disc],np.arange(0,1.01,.05)) for c,v in MV.items()}
    n0=ds[np.where(per==1)[0][0]];SV={c:D[c].values.astype(np.float32) for c in SF};SQ={c:np.nanquantile(v[:n0:7],np.arange(0,1.01,.05)) for c,v in SV.items()}
    del D;NEG={};t0=time.time();rows=[];q=[1,2,4,6,14,16,18,19]
    while time.time()-t0<T:
        mc=[(str(c),int(rng.choice(q))) for c in rng.choice(MF,rng.integers(1,3),replace=False)];ok=cnt>0
        for c,i in mc:ok&=(MV[c]<MQ[c][i]) if i<10 else (MV[c]>MQ[c][i])
        if ok[per==0].sum()<25:continue
        for _ in range(6):
            sc=[(str(c),int(rng.choice(q))) for c in rng.choice(SF,2,replace=False)];rk=str(rng.choice(SF));sg=int(rng.choice([-1,1]));k=int(rng.choice([2,3,5]));e=int(rng.integers(len(EXS)))
            if (rk,sg) not in NEG:NEG[(rk,sg)]=SV[rk]*np.float32(sg)
            (a,i),(b,j)=sc;S=ev(ds,de,ok,si,SV[a],SV[b],SQ[a][i],SQ[b][j],1 if i>10 else -1,1 if j>10 else -1,NEG[(rk,sg)],k,Y[e],X[e],per,mon,int(si.max())+1)
            if S[0,0]<30:continue
            r=dict(m=str(mc),s=str(sc),rk=rk,sg=sg,k=k,e=e)
            for p in range(3):
                n=S[p,0];z=max(n,1);r.update({f"n{p}":n,f"w{p}":S[p,1]/z,f"r{p}":S[p,2]/z,f"min{p}":S[p,3],f"o{p}":S[p,4]/z,f"mo{p}":S[p,5],f"bw{p}":S[p,6]/max(S[p,7],1),f"nb{p}":S[p,7],f"bm{p}":S[p,8]})
            rows.append(r)
    pd.DataFrame(rows).to_parquet(f"data/swo_{sys.argv[1]}.parquet");print(len(rows))
