import sys, json; sys.path.insert(0, "src")
from common import *; from paths import *
PARAMS = dict(panic_window=10, panic_frac=0.05, breadth_max=0.30, n225_up=0.015, stock_d25=-0.20, max_per_day=5, close_tp=0.04, max_hold=10)
def select(p, P=PARAMS):
    m = (p[f"f15max{P['panic_window']}"] > P["panic_frac"]) & (p.n225_r1 > P["n225_up"]) & (p.d_ma25 < P["stock_d25"]) & (p.brdmin10 < P["breadth_max"])
    return p[m].sort_values(["date", "d_ma25"]).groupby("date").head(P["max_per_day"])
if __name__ == "__main__":
    p = pd.read_parquet("data/panel2.parquet")
    p = p[(p.fwd10.abs() < 0.8) & (p.r1.abs() < 0.5) & (p.turnover > 3e8)].dropna(subset=["fwd10","d_ma200"]); p["ret"] = p.fwd10 - COST
    s = dedupe(select(p)).reset_index(drop=True)
    hi, lo, cl = attach_paths(s, 10)
    r, hold = exit_ret(hi, lo, cl, None, PARAMS["close_tp"], None, PARAMS["max_hold"])
    s["r"] = r; s["hold"] = hold; s["yr"] = s.date.dt.year
    s[["date","ticker","d_ma25","r","hold"]].to_csv("results/trades.csv", index=False)
    print("ALL n=%d days=%d win=%.3f mean=%+.4f median=%+.4f hold=%.1f" % (len(s), s.date.nunique(), (r>0).mean(), r.mean(), np.median(r), hold.mean()))
    for lab, q in [("2006-2018", s[s.date<"2019"]), ("2019-2026", s[s.date>="2019"])]:
        print(f"{lab}: n={len(q)} win={(q.r>0).mean():.3f} mean={q.r.mean():+.4f}")
    print("worst trade %.3f, best %.3f, avg loss %.4f, avg win %.4f" % (r.min(), r.max(), r[r<=0].mean(), r[r>0].mean()))
    print(s.groupby("yr").r.agg(n="size", win=lambda x: (x>0).mean(), mean="mean").round(3).T.to_string())
    for c in (0.004, 0.006):
        rc = r - (c - COST); print(f"cost {c:.1%}: win={(rc>0).mean():.3f} mean={rc.mean():+.4f}")
    # ---- Monte Carlo 10,000: 日単位ブロック・ブートストラップ ----
    rng = np.random.default_rng(42); byday = [g.r.values for _, g in s.groupby("date")]
    nd_year = len(byday) / 20.9
    out = {}
    for horizon in (1, 3, 5, 20):
        W, M = [], []
        for _ in range(10000):
            k = max(1, rng.poisson(nd_year*horizon))
            x = np.concatenate([byday[j] for j in rng.integers(0, len(byday), k)])
            W.append((x>0).mean()); M.append(x.mean())
        W, M = np.array(W), np.array(M)
        out[horizon] = dict(win_p5=np.percentile(W,5), win_med=np.median(W), mean_p5=np.percentile(M,5), mean_med=np.median(M),
                            p_both=((W>=0.7)&(M>=0.03)).mean(), p_loss=(M<0).mean())
        print(f"MC {horizon:2d}年: 勝率 中央値{np.median(W):.2f} (5%点 {np.percentile(W,5):.2f}) / 平均 中央値{np.median(M):+.3f} (5%点 {np.percentile(M,5):+.3f}) / 両条件達成確率 {out[horizon]['p_both']:.1%} / 平均マイナス確率 {out[horizon]['p_loss']:.1%}")
    json.dump({"params": PARAMS, "mc": out}, open("results/final_summary.json", "w"), indent=1, default=float)
