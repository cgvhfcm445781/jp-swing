import sys, itertools; sys.path.insert(0, "src")
from common import *; from paths import *
p = pd.read_parquet("data/panel2.parquet")
p = p[(p.fwd10.abs() < 0.8) & (p.r1.abs() < 0.5) & (p.turnover > 3e8)].dropna(subset=["fwd10","d_ma200"]); p["ret"] = p.fwd10 - COST
# 全候補のパスを先に計算（d25<-0.12の母集団）
pool = p[(p.d_ma25 < -0.12) & (p.f15max10 > 0.02) & (p.n225_r1 > 0.005)].reset_index(drop=True)
hi, lo, cl = attach_paths(pool, 10); pool["i"] = np.arange(len(pool))
rows = []
for win, fth, up, d25, rk, ctp in itertools.product([5, 10], [0.03, 0.05, 0.08], [0.01, 0.015, 0.02, 0.03], [-0.15, -0.18, -0.20, -0.25],
                                                    ["atr", "rel5", "d_ma25"], [0.03, 0.04, 0.05]):
    m = (pool[f"f15max{win}"] > fth) & (pool.n225_r1 > up) & (pool.d_ma25 < d25)
    asc = rk != "atr"
    s = dedupe(pool[m].sort_values(["date", rk], ascending=[True, asc]).groupby("date").head(5))
    if len(s) < 30: continue
    r, h = exit_ret(hi[s.i], lo[s.i], cl[s.i], None, ctp, None, 10)
    tr = (s.date < "2019-01-01").values
    rows.append(dict(win=win, fth=fth, up=up, d25=d25, rk=rk, ctp=ctp, n=len(s), days=s.date.nunique(), win_all=(r>0).mean(), m_all=r.mean(),
                     win_tr=(r[tr]>0).mean(), m_tr=r[tr].mean(), win_te=(r[~tr]>0).mean(), m_te=r[~tr].mean()))
X = pd.DataFrame(rows); X.to_csv("results/robust.csv", index=False)
print("combos:", len(X))
print("全期間 勝率>=70% & 平均>=3% の割合:", ((X.win_all>=0.7)&(X.m_all>=0.03)).mean().round(3))
print("学習・テスト両方で達成の割合:", ((X.win_tr>=0.7)&(X.m_tr>=0.03)&(X.win_te>=0.7)&(X.m_te>=0.03)).mean().round(3))
for c in ["win","fth","up","d25","rk","ctp"]:
    print(X.groupby(c)[["win_all","m_all","n"]].mean().round(3).T.to_string(), "\n")
