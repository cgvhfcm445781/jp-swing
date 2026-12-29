import sys; sys.path.insert(0,'inago')
import numpy as np, pandas as pd, itertools, time
from sim import S, stat
s=S(); b=s.b; base=(b.C>=100)&(b.vol_ma20>5e7)&(b.Va>1e8); nl=b.lockU==0; T0=time.time()
P={ # 先回り/押し目/二段目/崩れの候補
 'surge押し目:ul20>=1,d5<-.08':base&(b.ul20>=1)&(b.d5<-.08),
 'surge押し目:ul20>=1,d25<-.1':base&(b.ul20>=1)&(b.d25<-.1),
 'ul20>=1,r3<-.2':base&(b.ul20>=1)&(b.r3<-.2),
 'ul20>=1 静か(vr<.5)':base&(b.ul20>=1)&(b.vr<.5)&(b.d25>0),
 '初動:vr>5,60日高値更新,r20<.1':base&nl&(b.vr>5)&(b.hh60>0)&(b.r20<.15)&(b.r1<.1),
 '静かな高値圏 sd小':base&(b.sd20<.012)&(b.hh250>-.02)&(b.vr>1.5),
 'r1<-.12 普通':base&(b.r1<-.12),
 'r1<-.12 & 地合い悪(br<.2)':base&(b.r1<-.12)&(b.mk_br<.2),
 '地合い悪 br<.1':base&(b.mk_br<.1),
 '地合い悪 br<.1,高sd':base&(b.mk_br<.1)&(b.sd20>.03),
 '地合い br<.1,ul20>=1':base&(b.mk_br<.1)&(b.ul20>=1),
 '市場急落日 mk<-.03 高sd':base&(b.mk_r1<-.03)&(b.sd20>.03),
 '市場急落日 mk<-.03 ul20':base&(b.mk_r1<-.03)&(b.ul20>=1),
 '市場急落後の反発日':base&(b.mk_br<.15)&(b.mk_r1>.01),
 'S r5>.5':base&(b.r5>.5)&nl,'S r5>.5 陰転':base&(b.r5>.4)&(b.r1<-.05),'S ul5>=2 陰転':base&(b.ul5>=2)&(b.r1<-.05),'S lockU':base&(b.lockU==1),'S r20>1':base&(b.r20>1),'S r20>1陰転':base&(b.r20>.8)&(b.r1<-.05)}
for nm,m in P.items():
    sd=-1 if nm[0]=='S' else 1; res=[]
    for en,(tp,ctp),hold,sl in itertools.product((0,1),((9,9),(.05,9),(.1,9),(.2,9),(9,.03)),(0,1,3,5,10,20),(.1,)):
        if en==1 and hold==0: continue
        t=s.run(m,sd,en,0,tp,sl,ctp,hold)
        if len(t)>=30: res.append(((t.ret>0).mean(),t.ret.mean(),en,tp,ctp,hold,t))
    a=max(res,key=lambda x:x[1]); w=max([r for r in res if r[1]>0] or res,key=lambda x:x[0])
    print(f"[{nm}] bestavg en{a[2]} tp{a[3]} ctp{a[4]} h{a[5]} {stat(a[6])}\n{'':10s} bestwin en{w[2]} tp{w[3]} ctp{w[4]} h{w[5]} {stat(w[6])}")
print(round(time.time()-T0))
