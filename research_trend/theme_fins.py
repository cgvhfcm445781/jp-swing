"""株価以外からのテーマ先行指標: 業種内の上方修正/好決算の広がり(過去20営業日) × 自分はまだ動いていない銘柄
探索=2022-2024 / 確認=2025-2026（事前に固定）。開示は当日夜までに確認→翌営業日寄付で買い"""
import sys,glob,itertools;sys.path[:0]=["research_trend","src"]
from explore1 import *;from events import build_events
def main():
    d=pd.read_parquet("data/jq_all.parquet");v=d.groupby("ticker").value.transform(lambda x:x.rolling(20,min_periods=15).mean());rk=v.groupby(d.date).rank(ascending=False)
    d=d[d.ticker.isin(d.ticker[(rk<=900)&(v>3e8)].unique())];M=mats(d);F=build(M,sec,900,3e8);C=M["close"];ix=C.index
    fs=[pd.read_parquet(f) for f in sorted(glob.glob("data/jq/fins/*.parquet"))];f=pd.concat([x for x in fs if len(x)],ignore_index=True);e=build_events(f);print("開示",len(e),e.dt.min(),e.dt.max(),"上方修正",(e.rev_op>.05).sum())
    e["ticker"]=e.code+".T";e=e[e.ticker.isin(C.columns)];e["ti"]=ix.searchsorted(e.dt.values);e=e[e.ti<len(ix)]
    def mat(q,val=1.):
        A=np.zeros(C.shape,np.float32);np.maximum.at(A,(q.ti.values,C.columns.get_indexer(q.ticker)),np.float32(val));return pd.DataFrame(A,ix,C.columns)
    up=mat(e[e.rev_op>.05]);dn=mat(e[e.rev_op<-.05]);an=mat(e[e.rev_op.notna()]);s=pd.Series(sec).reindex(C.columns);U=F["U"]
    own=up.rolling(20,min_periods=1).max();up60=up.rolling(60,min_periods=1).max();yo=mat(e[e.yoy_op>.3]).rolling(20,min_periods=1).max()
    net=(own-dn.rolling(20,min_periods=1).max()).where(U);cnt=U.T.groupby(s).sum().T
    sb=net.T.groupby(s).mean().T.where(cnt>=8);rkS=sb.rank(axis=1,pct=True);chg=(sb-sb.shift(20)).rank(axis=1,pct=True)
    X=lambda a:a.reindex(columns=s.values).set_axis(C.columns,axis=1)
    SB,SC,RS=X(sb),X(chg),X(rkS);m=F["m"];wk=np.r_[False,ix.to_period("W")[1:]!=ix.to_period("W")[:-1]]
    P={"広がり上位×未反応":((RS>.85)&(own==0)&(F["rk20"]<.6)&(F["d75"]>0),SB*10-F["r20"]),"広がり急増×未反応":((SC>.85)&(SB>0)&(own==0)&(F["rk20"]<.6),SC-F["r20"]),
       "広がり上位×自分も修正":((RS>.85)&(own>0),SB),"広がり上位×主役":((RS>.85)&(F["rk120"]>.8),F["r120"]),"自分の上方修正直後":(up>0,F["r1"]),"上方修正×無反応":((up>0)&(F["r1"].abs()<.02),-F["r20"]),
       "好決算広がり×主役":((X(yo.where(U).T.groupby(s).mean().T.rank(axis=1,pct=True))>.85)&(F["rk120"]>.8),F["r120"]),"対照:全銘柄":(U,F["val20"])}
    rows=[]
    for (n,(mk,sc)),(rn,rg) in itertools.product(P.items(),(("常時",m.b25>-1),("上昇相場",m.b75>.5),("押し目",(m.b25min<.25)&(m.m5>.02)))):
        days=rg.fillna(False).values&(wk if "自分の" not in n and "無反応" not in n else True);s0=pick(F,mk,sc,5,days=days)
        for sl,tp,h,l in((.095,.08,20,1),(.095,.12,40,1),(.095,.15,60,1),(.07,.12,40,1)):
            q=run(M,s0,sl=sl,tp=tp,hold=h,limit=l) if len(s0) else s0
            for p,a,b in(("22-24","2022","2025"),("25-26","2025","2027")):
                z=q[(q.date>=a)&(q.date<b)] if len(q) else q;B=z.groupby("date").ret.mean() if len(z) else pd.Series(dtype=float)
                rows.append(dict(rule=n,reg=rn,tp=tp,sl=sl,p=p,**st(z),bwin=(B>0).mean(),bmean=B.mean(),bworst=B.min()))
    R=pd.DataFrame(rows);R.to_csv("data/theme.csv",index=False);pd.set_option("display.width",220);pd.set_option("display.unicode.east_asian_width",True)
    print(R.pivot_table(index=["reg","rule"],columns="p",values=["n","win","mean","bwin"]).round(3).to_string())
    k=R[R.p=="22-24"].merge(R[R.p=="25-26"],on=["rule","reg","tp","sl"],suffixes=("","_後"));g=k[(k.win>=.65)&(k["mean"]>=.04)&(k.n>=20)];print("探索で65%/4%以上:",len(g),"/",len(k));print(g[["rule","reg","tp","sl","n","win","mean","worst","n_後","win_後","mean_後","worst_後"]].round(3).to_string())
main()
