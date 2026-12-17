import sys; sys.path.insert(0, "src")
from common import *; from paths import *
p = pd.read_parquet("data/panel2.parquet")
p = p[(p.fwd10.abs() < 0.8) & (p.r1.abs() < 0.5) & (p.turnover > 3e8)].dropna(subset=["fwd10","d_ma200"]); p["ret"] = p.fwd10 - COST
cands = {
 "A f15max10>5 & n225up2 & d25<-20 [atr]": ((p.f15max10>0.05)&(p.n225_r1>0.02)&(p.d_ma25<-0.20), "atr", False),
 "B brdmin5<15 & d25<-20 [atr]": ((p.brdmin5<0.15)&(p.d_ma25<-0.20), "atr", False),
 "C f15max5>10 & n225up2 & dd52<-30&r1>0 [rel5]": ((p.f15max5>0.10)&(p.n225_r1>0.02)&(p.dd52<-0.30)&(p.r1>0), "rel5", True),
 "D f15max10>5 & n225up2 & d25<-10&r1>0 [rel5]": ((p.f15max10>0.05)&(p.n225_r1>0.02)&(p.d_ma25<-0.10)&(p.r1>0), "rel5", True),
 "E brdmin5<15 & d25<-15 [atr]": ((p.brdmin5<0.15)&(p.d_ma25<-0.15), "atr", False),
}
rows = []
for name, (m, rk, asc) in cands.items():
    s = dedupe(p[m].sort_values(["date", rk], ascending=[True, asc]).groupby("date").head(5)).reset_index(drop=True)
    hi, lo, cl = attach_paths(s, 15); tr = (s.date < "2019-01-01").values
    for H in (10, 12, 15):
        for tp in (None, 0.04, 0.05, 0.06, 0.08, 0.10):
            for ctp in (None, 0.03, 0.05):
                if tp and ctp: continue
                for sl in (None, 0.10, 0.15):
                    r, hold = exit_ret(hi, lo, cl, tp, ctp, sl, H)
                    rows.append(dict(rule=name[:1], H=H, tp=tp, ctp=ctp, sl=sl, n_tr=tr.sum(), win_tr=(r[tr]>0).mean(), m_tr=r[tr].mean(),
                                     n_te=(~tr).sum(), win_te=(r[~tr]>0).mean(), m_te=r[~tr].mean(), hold=hold.mean()))
X = pd.DataFrame(rows); X.to_csv("results/exits.csv", index=False)
pd.set_option("display.width", 250)
X["ok"] = (X[["win_tr","win_te"]].min(axis=1)>=0.7)&(X[["m_tr","m_te"]].min(axis=1)>=0.03)
print(X[X.H==10].sort_values(["rule","win_tr"]).round(3).groupby("rule").tail(6).to_string())
print("\nboth periods pass:"); print(X[X.ok].round(3).to_string())
