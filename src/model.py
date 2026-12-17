import sys; sys.path.insert(0, "src")
from common import *
import lightgbm as lgb
FEATS = ["d_ma5","d_ma25","d_ma75","d_ma200","ma200_slope","r1","r3","r5","r10","r20","r60","rsi2","rsi3","rsi14",
         "atr","vol20","vratio","dd52","bb","clv","down_streak","gap","n225_r5","n225_r20","n225_d200","n225_d25",
         "n225_rsi2","topix_etf_r5","topix_etf_d200","breadth25","adv_ratio25","xs_r5_rank","xs_r20_rank","rel5"]
def walk_forward(p, start_year=2011, target_thr=0.03, H=10):
    p = p.copy(); p["y"] = (p.ret > target_thr).astype(int); out = []
    for yr in range(start_year, p.date.dt.year.max()+1):
        te_mask = p.date.dt.year == yr
        tr = p[p.date < pd.Timestamp(f"{yr}-01-01") - pd.Timedelta(days=20)]
        tr = tr.sample(min(len(tr), 600000), random_state=0)
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=500,
                               subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, verbose=-1)
        m.fit(tr[FEATS], tr.y)
        t = p[te_mask].copy(); t["score"] = m.predict_proba(t[FEATS])[:, 1]; out.append(t)
        print(yr, len(tr), flush=True)
    return pd.concat(out)
if __name__ == "__main__":
    p = load()
    oos = walk_forward(p)
    oos[["date","ticker","ret","fwd10","fhi","flo","score","close","entry","mkt_fwd10"]+FEATS].to_parquet("data/oos.parquet")
