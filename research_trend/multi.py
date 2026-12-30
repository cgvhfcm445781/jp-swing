"""資産横断テーマ・モメンタムバスケット: 月1回、上昇上位Nを分散購入し、バスケット全体で利確/損切り
判定は終値、売買は翌営業日寄付。1回=1バスケット。コスト0.2%"""
import itertools;from etf_lib import *
US="SPY QQQ IWM EFA EEM EWJ VNQ GLD SLV DBC TLT XLE XLK SMH XLV XLP XLU XLF XLI XLB IBB XME FXI EWZ EWY EWT INDA EWA EWC EWG GDX ITA IGV HYG".split()
JP=[x+".T" for x in "1306 1321 1343 1489 1540 1541 1542 1545 1547 1671 1678 1615 1617 1621 1622 1624 1625 1626 1629 1630 1631 1633 1655 1681 2621 2644 1591 1577".split()]
def panel(tk,start,yen=False):
    d=pickle.load(open("data/etf_clean.pkl","rb"));d=d[d.ticker.isin(tk)&(d.date>=start)&(d.date<="2026-12-29")];M=mats(d);C=M["close"]
    n=C.notna().sum(axis=1);ok=n>=.6*n.rolling(250,min_periods=1).max();C=C[ok].ffill(limit=5);O=M["open"][ok].fillna(C)
    if yen:
        fx=pd.read_parquet("data/global.parquet").usdjpy_c.ffill();fx.index=pd.to_datetime(fx.index);fx=fx.reindex(C.index,method="ffill");C=C.mul(fx,axis=0);O=O.mul(fx,axis=0)
    return O,C
def weights(C,lb,N,wt,ma):
    if lb=="avg":mom=sum(C/C.shift(k)-1 for k in(63,126,252))/3
    else:mom=C/C.shift(lb)-1
    v=C.pct_change(fill_method=None).rolling(60).std();ok=(mom>0)&C.shift(252).notna()
    if ma:ok&=C>C.rolling(200).mean()
    return mom.where(ok),v
def trades(O,C,mom,v,N,wt,tp,sl,hold,cap=.35,minn=3,every="M",cost=COST,vt=None,volN=60):
    idx=C.index;p=idx.to_period("M") if every=="M" else idx.to_period("W");ent=np.where(p[1:]!=p[:-1])[0];Ov,Cv=O.values,C.values;R=[]   # 月末最終営業日の終値で判定
    for t in ent:
        m=mom.values[t];c=np.where(np.isfinite(m)&np.isfinite(v.values[t]))[0]
        if len(c)<minn or t+1>=len(idx):continue
        s=c[np.argsort(-m[c])][:N];w=1/v.values[t,s] if wt=="iv" else np.ones(len(s));w=w/w.sum()
        for _ in range(5):w=np.minimum(w,max(cap,1/len(s)));w=w/w.sum()
        if vt:   # 現金を混ぜて推定変動率をvt以下に（相関込み、過去60日）
            z=(Cv[t-volN+1:t+1][:,s]/Cv[t-volN:t][:,s]-1)@w;w=w*min(1,vt/(np.nanstd(z)*250**.5))
        e=Ov[t+1,s];end=min(t+1+hold,len(idx)-1);path=(Cv[t+1:end+1][:,s]/e-1)@w;h=np.where((path>=tp)|(path<=-sl))[0]
        if len(h) and t+1+h[0]+1<len(idx):x=t+2+h[0]
        elif t+1+hold<len(idx):x=t+1+hold
        else:continue
        R.append((idx[t],(Ov[x,s]/e-1)@w-cost*w.sum(),x-t-1,",".join(C.columns[s])))
    return pd.DataFrame(R,columns=["date","ret","days","hold"])
def sm(q):
    r=q.ret;return dict(n=len(q),win=(r>0).mean(),mean=r.mean(),worst=r.min(),o10=(r<-.10).sum(),days=q.days.mean()) if len(q) else dict(n=0)
if __name__=="__main__":
    O,C=panel(US,"2003-01-01");rows=[]
    for lb,ma in itertools.product((126,252,"avg"),(0,1)):
        mom,v=weights(C,lb,0,0,ma)
        for N,wt,tp,sl,h in itertools.product((3,5,8,12),("eq","iv"),(.07,.10,.13),(.07,.085),(126,252)):
            q=trades(O,C,mom,v,N,wt,tp,sl,h);q=q[q.date<"2015-01-01"];rows.append(dict(lb=str(lb),ma=ma,N=N,wt=wt,tp=tp,sl=sl,h=h,**sm(q)))
    X=pd.DataFrame(rows);X.to_csv("data/multi_disc.csv",index=False);pd.set_option("display.width",200)
    for c in("lb","ma","N","wt","tp","sl","h"):print(X.groupby(c)[["n","win","mean","worst","o10","days"]].mean().round(3).to_string())
    print("合格",((X.win>=.7)&(X["mean"]>=.05)&(X.worst>=-.1)).mean());print(X[(X.worst>=-.1)].sort_values("mean",ascending=False).head(15).round(3).to_string())
