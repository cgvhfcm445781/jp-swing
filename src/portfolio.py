"""資金全体で見た成績: 毎週3銘柄(各1/6) + 反発ルール(各1/10) を実際の配分で運用した場合の資産推移"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from jq_data import load_bars, calendar
COST = 0.002
def weekly_trades():
    o = pd.read_parquet("data/oos_td_s3_10.parquet"); q = o[(o.val20 > 1e9) & (o.vol20 < 0.03) & (o.date >= "2024-03-25")].copy()
    q["wk"] = q.date.dt.to_period("W"); q = q[q.date == q.groupby("wk").date.transform("min")]
    t = q.sort_values("score", ascending=False).groupby("date").head(3); t = t[t.date >= "2024-04-01"]
    return t[["date", "ticker"]].assign(w=1/6, strat="weekly")
def rebound_trades():
    t = pd.read_csv("results/trades_crash_sector.csv", parse_dates=["date"]); t = t[t.date >= "2024-04-01"]
    return t[["date", "ticker"]].assign(w=0.10, strat=t.src)
def path(p, sig):
    """シグナル日の翌営業日寄付で買い→TP3%(終値)翌寄付/SL-10%(窓は寄付)/10日目翌寄付。日々の評価額倍率を返す"""
    p = p[p.index > sig]
    if len(p) < 2: return None
    e = p.AdjO.iloc[0]; stop = e * 0.9; vals = {}; pend = False
    for i in range(len(p)):
        d, op, lo, cl = p.index[i], p.AdjO.iloc[i], p.AdjL.iloc[i], p.AdjC.iloc[i]
        if i > 0 and (pend or op <= stop): vals[d] = op / e * (1 - COST); return pd.Series(vals), True
        if lo <= stop: vals[d] = stop / e * (1 - COST); return pd.Series(vals), True
        vals[d] = cl / e; pend = cl >= e * 1.03 or i >= 9
    return pd.Series(vals), False
def run(trades, px, days):
    eq = 1.0; cash = 1.0; open_ = []; curve = {}; closed = []
    tr = trades.sort_values("date"); idx = 0; tl = list(tr.itertuples())
    allv = {}
    for r in tl:
        p = px.get(r.ticker)
        if p is None: continue
        s = path(p, r.date)
        if s is None: continue
        allv[(r.ticker, r.date)] = (s[0], r.w, r.strat)
    starts = {}
    for k, (s, w, st) in allv.items(): starts.setdefault(s.index[0], []).append((k, s, w, st))
    hold = []
    for d in days:
        for k, s, w, st in starts.get(d, []):
            amt = min(w * eq, cash)
            if amt <= 0: continue
            cash -= amt; hold.append([k, s, amt, st])
        val = 0; keep = []
        for h in hold:
            k, s, amt, st = h
            v = amt * s.get(d, np.nan)
            if np.isnan(v): v = amt * s[s.index <= d].iloc[-1]
            if d >= s.index[-1]: cash += v; closed.append((k[0], k[1], s.index[-1], s.iloc[-1] - 1, st))
            else: val += v; keep.append(h)
        hold = keep; eq = cash + val; curve[d] = eq
    return pd.Series(curve), pd.DataFrame(closed, columns=["ticker", "signal", "exit", "ret", "strat"])
def stats(c, closed, name):
    r = c.pct_change().dropna(); dd = c / c.cummax() - 1
    yrs = (c.index[-1] - c.index[0]).days / 365.25; cagr = c.iloc[-1] ** (1 / yrs) - 1
    under = (dd < 0).astype(int); runs = under.groupby((under != under.shift()).cumsum()).sum().max()
    streak = closed.sort_values("exit").ret.lt(0).astype(int); ls = streak.groupby((streak != streak.shift()).cumsum()).sum().max()
    m = c.resample("ME").last().pct_change().dropna()
    print(f"{name}: 年率{cagr:+.1%} 最大DD{dd.min():.1%} DD最長{runs}営業日 シャープ{r.mean()/r.std()*np.sqrt(245):.2f} 最悪月{m.min():+.1%} プラス月{(m>0).mean():.0%} 最長連敗{ls}回 取引{len(closed)}")
    return m
if __name__ == "__main__":
    days = [pd.Timestamp(d) for d in calendar("2024-03-20", "2026-12-30")]
    b = load_bars([d.strftime("%Y-%m-%d") for d in days]); b = b[b.Code.str[4] == "0"]; b["ticker"] = b.Code.str[:4] + ".T"; b["Date"] = pd.to_datetime(b.Date)
    W, R = weekly_trades(), rebound_trades()
    b = b[b.ticker.isin(set(W.ticker) | set(R.ticker))]
    px = {t: g.set_index("Date")[["AdjO", "AdjL", "AdjC"]].sort_index() for t, g in b.groupby("ticker")}
    n = load_bars([d.strftime("%Y-%m-%d") for d in days]); n = n[n.Code == "13210"].assign(Date=lambda x: pd.to_datetime(x.Date)).set_index("Date").AdjC.sort_index()
    bh = n / n.iloc[0]
    out = {}
    for name, T in [("毎週3銘柄のみ", W), ("毎週＋反発ルール", pd.concat([W, R]))]:
        c, cl = run(T, px, days); m = stats(c, cl, name); out[name] = c
        c.to_csv(f"results/portfolio/{'weekly' if len(T)==len(W) else 'all'}_equity.csv")
    stats(bh[bh.index >= out["毎週3銘柄のみ"].index[0]], pd.DataFrame({"ret": [0], "exit": [days[0]]}), "参考: 日経225(1321)を持ちっぱなし")
    import quantstats as qs
    qs.reports.html(out["毎週3銘柄のみ"].pct_change().dropna(), benchmark=bh.pct_change().dropna(), output="results/portfolio/weekly_report.html", title="毎週3銘柄ルール（各1/6）")
    print("年別:", out["毎週3銘柄のみ"].resample("YE").last().pct_change().fillna(out["毎週3銘柄のみ"].resample("YE").last().iloc[0]-1).round(3).to_dict())
    print("日経と日次リターンの相関", round(out["毎週3銘柄のみ"].pct_change().corr(bh.pct_change()), 2))
