import sys; sys.path.insert(0,'inago')
import numpy as np, pandas as pd, itertools, time, pickle
from numba import njit, prange
from sim import S, stat
EX={'L_o_tp15_h5':dict(tp=.15,hold=5),'L_o_tp10_h10':dict(tp=.10,hold=10),'L_o_tp20_h20':dict(tp=.2,hold=20),'L_o_c3_h10':dict(ctp=.03,hold=10),'L_o_day':dict(hold=0),'L_c_on':dict(entry=1,hold=1,ctp=-9.),
    'L_dip5_tp10_h5':dict(entry=2,lim=-.05,tp=.10,hold=5),'L_dip10_tp10_h5':dict(entry=2,lim=-.10,tp=.10,hold=5),
    'S_o_tp15_h5':dict(side=-1,tp=.15,hold=5),'S_o_tp10_h10':dict(side=-1,tp=.10,hold=10),'S_o_day':dict(side=-1,hold=0),'S_up5_day':dict(side=-1,entry=2,lim=.05,hold=0),'S_up10_h3':dict(side=-1,entry=2,lim=.10,tp=.15,hold=3),'S_c_tp15_h5':dict(side=-1,entry=1,tp=.15,hold=5)}
Q={'r1':[-.15,-.1,-.05,0,.05,.1,.15],'r2':[-.2,-.1,.1,.2,.3],'r5':[-.3,-.2,-.1,0,.1,.2,.4,.7],'r20':[-.4,-.25,-.1,0,.2,.5,1],'r60':[-.4,-.2,0,.3,1],'vr':[.5,1,2,5,10,30],'sd20':[.02,.03,.045,.07],
   'hh60':[-.4,-.2,-.05,0,.1],'hh250':[-.6,-.3,0,.1],'d25':[-.3,-.2,-.1,0,.1,.3,.6],'d5':[-.15,-.07,0,.07,.15],'clv':[.1,.3,.7,.95],'gap':[-.07,-.02,0,.02,.07],'body':[-.1,-.04,0,.04,.1],'rng':[.05,.1,.2],
   'ul5':[.5,1.5,2.5],'ul20':[.5,1.5,3.5],'mx20':[.1,.2],'streak':[.5,2.5,4.5],'mk_r1':[-.01,0,.01],'mk_br':[.2,.35,.6,.8],'nul':[5,10,20],'C':[300,1000,3000],'vol_ma20':[1e8,5e8,2e9],'age':[60,250],'LL':[.5],'lockU':[.5],'mgn':[1.5]}
@njit(parallel=True)
def scan(ptr,ix,M,ret,day,dyr,trip):
    n=len(trip); nd=len(dyr); out=np.zeros((n,8),np.float32)
    for q in prange(n):
        a,b,c=trip[q]
        cn=np.zeros(nd,np.int32); cs=np.zeros(nd,np.float64); cw=np.zeros(nd,np.int32); N=0
        for z in range(ptr[a],ptr[a+1]):
            i=ix[z]
            if M[b,i] and M[c,i]:
                r=ret[i]
                if r!=r: continue
                d=day[i]; cn[d]+=1; cs[d]+=r; cw[d]+=r>0; N+=1
        D=0; W=0.; A=0.; ya=np.zeros(3); yn=np.zeros(3); yw=np.zeros(3)
        for d in range(nd):
            if cn[d]: 
                D+=1; m=cs[d]/cn[d]; w=cw[d]/cn[d]; W+=w; A+=m; y=dyr[d]; ya[y]+=m; yn[y]+=1; yw[y]+=w
        out[q,0]=N; out[q,1]=D
        if D: out[q,2]=W/D; out[q,3]=A/D
        for y in range(3): out[q,4+y]=yw[y]/yn[y] if yn[y]>=8 else 0
        out[q,7]=min(ya[0]/max(yn[0],1),ya[1]/max(yn[1],1),ya[2]/max(yn[2],1))
    return out
def pool(s):
    b=s.b; b['mgn']=pd.to_numeric(b.Mrgn,errors='coerce').fillna(1)
    return ((b.C>=100)&(b.vol_ma20>3e7)&(b.Va>1e8)&((b.r1.abs()>.07)|(b.vr>6)|(b.ul5>=1)|(b.LL==1)|(b.r5.abs()>.15))).values
def conds(b):
    return [(f,op,v) for f,vs in Q.items() for v in vs for op in '<>']
if __name__=='__main__':
    T0=time.time(); s=S(); m=pool(s); b=s.b; b['row']=np.arange(len(b)); m=m&(b.Date>='2022-01-04').values
    sub=b[m]; CD=conds(b); M=np.array([(sub[f].values>v) if op=='>' else (sub[f].values<v) for f,op,v in CD]); k=M.sum(1); keep=(k>300); CD=[c for c,z in zip(CD,keep) if z]; M=M[keep]; k=k[keep]
    o=np.argsort(k); M=M[o]; CD=[CD[i] for i in o]; ix=np.concatenate([np.flatnonzero(x) for x in M]); ptr=np.r_[0,np.cumsum(M.sum(1))]
    trip=np.array([t for t in itertools.combinations(range(len(CD)),3) if len({CD[i][0] for i in t})==3],np.int32)
    ud,day=np.unique(sub.Date.values,return_inverse=True); dyr=(pd.DatetimeIndex(ud).year-2022).values.astype(np.int64)
    print('pool',len(sub),'conds',len(CD),'triples',len(trip),round(time.time()-T0),flush=True)
    names=list(EX); part=names[int(sys.argv[1])::int(sys.argv[2])]; res=[]
    pos=np.full(len(b),-1); pos[sub.row.values]=np.arange(len(sub))
    for nm in part:
        t=s.run(m,**EX[nm]); ret=np.full(len(sub),np.nan); ret[pos[t.i.values]]=t.ret.values
        r=scan(ptr,ix,M,ret,day,dyr,trip)
        ok=(r[:,1]>=40)&(r[:,2]>=.66)&(r[:,3]>=.02)&(r[:,4:7].min(1)>=.58)&(r[:,7]>0)
        print(nm,'全体勝率%.2f 平均%.4f'%(np.nanmean(ret>0),np.nanmean(ret)),'合格',ok.sum(),'/',(r[:,1]>=40).sum(),round(time.time()-T0),flush=True)
        for q in np.flatnonzero(ok): res.append((nm,[CD[i] for i in trip[q]],*map(float,r[q])))
    pickle.dump(res,open(f'data/scan{sys.argv[1]}.pkl','wb')); print('done',len(res))
