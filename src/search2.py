import sys, itertools; sys.path.insert(0, "src")
from common import *
p = load(); day = pd.read_parquet("data/day.parquet")
n225 = pd.read_parquet("data/index.parquet").n225.ffill()
day["n225_r1"] = n225.pct_change().reindex(day.index)
for k in (3, 5, 10): day[f"f15max{k}"] = day.f15.rolling(k).max(); day[f"brdmin{k}"] = day.brd.rolling(k).min()
day["n225d25min5"] = day.n225d25.rolling(5).min()
p = p.merge(day[["n225_r1","f15max3","f15max5","f15max10","brdmin3","brdmin5","brdmin10","n225d25min5","f15"]].reset_index(), on="date", how="left")
p.to_parquet("data/panel2.parquet")
D = {  # day-level
 "f15max5>5%": p.f15max5>0.05, "f15max5>10%": p.f15max5>0.10, "f15max10>5%": p.f15max10>0.05,"f15max10>10%": p.f15max10>0.10,
 "brdmin5<10": p.brdmin5<0.10, "brdmin5<15": p.brdmin5<0.15, "brdmin10<10": p.brdmin10<0.10,
 "n225min5<-6": p.n225d25min5<-0.06, "n225min5<-8": p.n225d25min5<-0.08,
}
R = {"n225up": p.n225_r1>0, "n225up1": p.n225_r1>0.01, "n225up2": p.n225_r1>0.02, "any": p.n225_r1>-9}
S = {"d25<-10": p.d_ma25<-0.10, "d25<-15": p.d_ma25<-0.15, "d25<-20": p.d_ma25<-0.20,
     "d25<-10&r1>0": (p.d_ma25<-0.10)&(p.r1>0), "d25<-15&r1>0": (p.d_ma25<-0.15)&(p.r1>0),
     "d25<-10&clv>.6": (p.d_ma25<-0.10)&(p.clv>0.6), "d25<-15&clv>.6": (p.d_ma25<-0.15)&(p.clv>0.6),
     "rsi14<30&r1>0": (p.rsi14<30)&(p.r1>0), "dd52<-30&r1>0": (p.dd52<-0.30)&(p.r1>0)}
RANK = {"rel5": ("rel5", True), "d25": ("d_ma25", True), "atr_hi": ("atr", False), "turn": ("turnover", False)}
def evalset(s, rk):
    k, asc = RANK[rk]
    s = s.sort_values(["date", k], ascending=[True, asc]).groupby("date").head(5)
    return dedupe(s)
rows = []
for (dn, dm), (rn, rm), (sn, sm) in itertools.product(D.items(), R.items(), S.items()):
    base = p[dm & rm & sm]
    if len(base) < 50: continue
    for rk in RANK:
        s = evalset(base, rk)
        a = s[s.date < "2019-01-01"]; b = s[s.date >= "2019-01-01"]
        if len(a) < 40 or len(b) < 20: continue
        rows.append(dict(day=dn, rev=rn, stk=sn, rank=rk, n_tr=len(a), d_tr=a.date.nunique(), win_tr=(a.ret>0).mean(), m_tr=a.ret.mean(),
                         n_te=len(b), d_te=b.date.nunique(), win_te=(b.ret>0).mean(), m_te=b.ret.mean()))
X = pd.DataFrame(rows); X.to_csv("results/search2.csv", index=False)
pd.set_option("display.width", 250)
sel = X[(X.win_tr >= 0.65) & (X.m_tr >= 0.03)].sort_values("win_tr", ascending=False)
print(len(X), len(sel)); print(sel.head(40).round(3).to_string())
print("pass test among selected:", ((sel.win_te>=0.7)&(sel.m_te>=0.03)).mean())
