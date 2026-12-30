"""ウォークフォワード学習(過去のみ・60営業日の空白)→ 予測が過去分布の極端な上位のときだけ買う。引数: 目的変数番号"""
from explore1 import *;import lightgbm as lgb
TG=[dict(sl=.095,tp=.08,hold=20,limit=0),dict(sl=.095,tp=.15,hold=60,limit=1),dict(sl=.095,tp=9.,hold=40,limit=0),dict(sl=.095,tp=.10,hold=40,limit=1)]
def table():
    M,F=pickle.load(open("data/cache_all.pkl","rb"));U=F["U"].values.copy();U[:260]=False
    t,s=np.where(U);D={"ti":t,"si":s}
    for k,X in F.items():
        if k in("m","U","U2"):continue
        D[k]=X.values[t,s].astype("float32")
    D["lval"]=np.log10(F["val20"].values[t,s])
    for c in F["m"].columns:
        if c!="mkt":D["m_"+c]=F["m"][c].values[t].astype("float32")
    g=pd.read_parquet("data/global.parquet");g.index=pd.to_datetime(g.index);x=pd.DataFrame(index=g.index)
    for k in("spx","sox","usdjpy","us10y","kospi","copper"):
        c=g[k+"_c"].ffill();
        for n in(1,5,20,60):x[f"g_{k}{n}"]=c/c.shift(n)-1
    x["g_vix"]=g.vix_c.ffill();x["g_vix20"]=x.g_vix/x.g_vix.rolling(20).max()
    x=x.reindex(M["close"].index,method="ffill")       # 米国の同日終値は日本の翌朝寄付前に確定
    for c in x:D[c]=x[c].values[t].astype("float32")
    D=pd.DataFrame(D)
    for i,e in enumerate(TG):
        a=[M[c].values.astype(float) for c in("open","high","low","close")]
        D[f"y{i}"],D[f"x{i}"]=sim(*a,t.astype(np.int64),s.astype(np.int64),e["sl"],e["tp"],0.,e["hold"],e["limit"])
    D["date"]=M["close"].index[t];D["ticker"]=M["close"].columns[s];D.to_parquet("data/ml.parquet");print(D.shape)
if __name__=="__main__":
    if sys.argv[1]=="prep":table();sys.exit()
    i=int(sys.argv[1]);D=pd.read_parquet("data/ml.parquet");FE=[c for c in D if c not in("ti","si","date","ticker") and c[0] not in "xy"];o=[]
    for y in range(2011,2027,2):
        c=D.ti[D.date>=f"{y}-01-01"].min();tr=D[(D.ti<c-62)&(D.ti%3==0)&D[f"y{i}"].notna()]
        m=lgb.LGBMRegressor(n_estimators=250,learning_rate=.04,num_leaves=31,min_child_samples=1000,subsample=.6,subsample_freq=1,colsample_bytree=.5,reg_lambda=20,verbose=-1,n_jobs=2).fit(tr[FE],tr[f"y{i}"].clip(-.12,.3))
        te=D[(D.date>=f"{y}-01-01")&(D.date<f"{y+2}-01-01")];o.append(te[["ti","si","date","ticker","y0","y1","y2","y3","x0","x1","x2","x3"]].assign(s=m.predict(te[FE]).astype("float32")));print(y,len(tr),flush=True)
    pd.concat(o).to_parquet(f"data/mlo_{i}.parquet");print(pd.Series(m.feature_importances_,FE).sort_values().tail(12).to_dict())
