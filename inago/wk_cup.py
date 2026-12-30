"""全銘柄・全日の「カップの状態」。教科書型の定義は cup3.py ①と同じ。breakout後n日以内/取っ手形成中"""
import sys; sys.path.insert(0,'inago')
import numpy as np, pandas as pd
from numba import njit, prange
@njit(parallel=True)
def state(code,H,L,C,V,start):
    N=len(C); o=np.full((N,8),np.nan)
    for i in prange(N):
        s=start[i]
        if i-s<200: continue
        l=i-160
        for j in range(i-160,i-29):
            if H[j]>H[l]: l=j
        if l<=i-160: continue
        bt=l+1
        for j in range(l+1,i-5):
            if L[j]<L[bt]: bt=j
        if bt-l<7 or i-bt<10: continue
        r=bt+3
        for j in range(bt+3,i):
            if H[j]>=H[r]: r=j
        if i-r<3 or i-r>30: continue
        m=L[r+1]
        for j in range(r+1,i): m=min(m,L[j])
        p=L[l]
        for j in range(max(s,l-120),l): p=min(p,L[j])
        dep=1-L[bt]/H[l]; rr=H[r]/H[l]; hd=1-m/H[r]; pr=H[l]/p-1; k=C[i]/H[r]-1
        loose=(.10<=dep<=.55) and (.80<=rr<=1.10) and (.02<=hd<=.20) and m>=L[bt]+.4*(H[r]-L[bt])
        text=loose and (.12<=dep<=.35) and (.93<=rr<=1.07) and pr>.3 and hd<.12
        o[i]=np.array([loose,text,k,dep,rr,hd,pr,i-l])
    return o
if __name__=='__main__':
    b=pd.read_parquet('data/panel.parquet',columns=['Code','Date','AdjH','AdjL','AdjC','Va']); cd=b.Code.astype('category').cat.codes.values.astype(np.int64)
    st=pd.Series(np.arange(len(b))).groupby(cd).transform('min').values
    o=state(cd,*[b[c].values.astype(float) for c in('AdjH','AdjL','AdjC')],b.Va.fillna(0).values.astype(float),st)
    d=pd.DataFrame(o,columns=['loose','text','c_brk','c_dep','c_rim','c_hd','c_prior','c_len']); d['Code'],d['date']=b.Code.values,b.Date.values
    g=lambda x:x.groupby(d.Code,sort=False)
    for nm in('loose','text'):
        ok=d[nm]==1; d[nm+'_bo']=(ok&(d.c_brk>0)).astype('int8'); d[nm+'_hd']=(ok&(d.c_brk<=0)&(d.c_brk>-.08)).astype('int8')
        d[nm+'_bo10']=g(d[nm+'_bo']).transform(lambda x:x.rolling(10,min_periods=1).max()).astype('int8'); d[nm+'_any']=np.maximum(d[nm+'_bo10'],d[nm+'_hd'])
    d['ticker']=d.Code.str[:4]+'.T'; d.drop(columns=['Code','loose','text']).to_parquet('data/wk_cup.parquet'); print(d.filter(regex='_(bo|hd|any)').mean().round(4).to_dict())
