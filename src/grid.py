import sys, itertools; sys.path.insert(0, "src")
from common import *
p = load()
base = p[(p.d_ma25 < -0.08)].copy()   # 売られ過ぎ母集団
conds = {
 "d25<-12": base.d_ma25<-0.12, "d25<-15": base.d_ma25<-0.15, "d25<-18": base.d_ma25<-0.18,"d25<-22": base.d_ma25<-0.22,
 "r5<-8": base.r5<-0.08, "r5<-12": base.r5<-0.12,
 "rsi14<25": base.rsi14<25, "rsi14<20": base.rsi14<20,
 "dd52<-25": base.dd52<-0.25, "dd52>-25": base.dd52>-0.25,
 "brd<20": base.breadth25<0.20, "brd<10": base.breadth25<0.10, "brd>30": base.breadth25>0.30,
 "n225d25<-5": base.n225_d25<-0.05, "n225d25<-8": base.n225_d25<-0.08,
 "rel5<-5": base.rel5<-0.05, "rel5>-3": base.rel5>-0.03,
 "d200>-5": base.d_ma200>-0.05, "d200<-15": base.d_ma200<-0.15,
 "vr>2": base.vratio>2, "vr<1.5": base.vratio<1.5,
 "clv>0.5": base.clv>0.5, "clv<0.3": base.clv<0.3,
 "streak>=4": base.down_streak>=4,
 "atr<3": base.atr<0.03, "atr>4": base.atr>0.04,
 "n225rsi2<10": base.n225_rsi2<10, "n225r5<-5": base.n225_r5<-0.05,
 "slope>0": base.ma200_slope>0,
}
names = list(conds); M = {k: v.values for k, v in conds.items()}
istr = (base.date < "2019-01-01").values; ret = base.ret.values; dates = base.date.values
rows = []
for r in (1, 2, 3):
    for combo in itertools.combinations(names, r):
        m = np.logical_and.reduce([M[c] for c in combo])
        a = m & istr; b = m & ~istr
        if a.sum() < 150 or b.sum() < 80: continue
        rows.append(dict(rule=" & ".join(combo), n_tr=a.sum(), d_tr=len(np.unique(dates[a])), win_tr=(ret[a]>0).mean(), mean_tr=ret[a].mean(),
                         n_te=b.sum(), d_te=len(np.unique(dates[b])), win_te=(ret[b]>0).mean(), mean_te=ret[b].mean()))
R = pd.DataFrame(rows); R.to_csv("results/grid.csv", index=False)
print(len(R))
sel = R[(R.win_tr>=0.68)&(R.mean_tr>=0.03)&(R.d_tr>=40)].sort_values("win_tr", ascending=False)
print(len(sel)); pd.set_option("display.width",250); print(sel.head(40).round(3).to_string())
print("\n--- of those, also pass on test:", ((sel.win_te>=0.7)&(sel.mean_te>=0.03)).mean())
