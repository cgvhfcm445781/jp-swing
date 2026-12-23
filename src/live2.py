"""寄付前に実行: 前夜の海外指標＋前日までの全銘柄データ → 寄付での売買をDiscord通知
ルール（バックテスト results/trades_weekly_v2.csv と同一）:
  ・スコア = LightGBM（テクニカル/チャート線/決算/適時開示/海外指標）による「TP3%・SL10%・10日ルールの期待損益」
  ・買い: 週の最初の営業日の引けで上位3銘柄（売買代金10億円以上・変動率3%未満）→ 翌営業日（通常は火曜）の寄付で買い
  ・売り: 前日終値 ≥ 買値+3% → 寄付で売り / 逆指値-10% / 保有10営業日 → 寄付で売り
"""
import os, sys, json, datetime as dt
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, lightgbm as lgb, requests
from jq_data import calendar, update, load_bars, load_fins
from features import per_stock
from combo_panel import market_feats
from jq_panel import day_feats
from jq_model import add_chart, feats
from events import build_events
from overnight import global_feats, align_to_jp
from global_fetch import fetch as gfetch
from wf_global import GK
from track import fill_prices, summary
from live import discord
import jpx_margin
P = dict(k=3, min_val=1e9, max_vol=0.03, take_profit=0.03, stop_loss=0.10, max_hold=10)
ROOT = os.path.join(os.path.dirname(__file__), "..")
STATE = os.path.join(ROOT, "state", "positions2.json"); HIST = os.path.join(ROOT, "state", "score_hist.json")
MODEL = os.path.join(ROOT, "models", "lgb_weekly.txt")
def build_live_panel(today):
    days = calendar((pd.Timestamp(today) - pd.Timedelta(days=480)).strftime("%Y-%m-%d"), today)
    prev = [d for d in days if d < today]
    update("bars", prev[-320:]); update("fins", prev[-320:])
    b = load_bars(prev[-320:]).rename(columns={"Date":"date","Code":"code","AdjO":"open","AdjH":"high","AdjL":"low","AdjC":"close","AdjVo":"volume","Va":"value"})
    b = b[b.code.str[4] == "0"].dropna(subset=["close"]); b["ticker"] = b.code.str[:4] + ".T"; b["date"] = pd.to_datetime(b.date).astype("datetime64[ns]")
    m = pd.DataFrame(requests.get("https://api.jquants.com/v2/equities/master", headers={"x-api-key": os.environ.get("JQUANTS_API_KEY","proxy-injected")}, timeout=60).json()["data"])
    m = m[m.Code.str[4] == "0"]; m["ticker"] = m.Code.str[:4] + ".T"
    b = b[~b.ticker.isin(set(m[m.S33 == "9999"].ticker))]
    names = dict(zip(m.ticker, m.CoName)); s33 = dict(zip(m.ticker, m.S33))
    rows = []
    for t, g in b.groupby("ticker"):
        if len(g) < 120: continue
        x = per_stock(g.drop(columns=["code"]).sort_values("date"), 10); x["ticker"] = t; x["val20"] = g.sort_values("date").value.rolling(20).mean().values; rows.append(x)
    p = pd.concat(rows, ignore_index=True); p["S33"] = p.ticker.map(s33)
    cr = market_feats(p.copy())[["ticker","date","rk_val","f15max10","brdmin10"]].rename(columns={"f15max10":"c_f15max10","brdmin10":"c_brdmin10"})
    p = day_feats(p).merge(cr, on=["ticker","date"], how="left")   # モデル用=全銘柄ベース / 暴落ルール用=上位400銘柄ベース(c_)
    p = p[(p.val20 > 1e8) & (p.r1.abs() < 0.5)]
    last = p.date.max(); p = add_chart(p[p.date >= last - pd.Timedelta(days=200)])
    p = p[p.date == last].copy()
    e = build_events(load_fins()); e.to_parquet("data/events.parquet")
    from jq_model import add_events
    p = add_events(p)
    import tdnet_live, tdnet_feats
    tdnet_live.update(today)
    p = p.merge(tdnet_feats.build(p[["ticker", "date"]]), on=["ticker", "date"], how="left")
    g = gfetch(period="1y"); f = global_feats(g)
    keep = [f"{k}_r1" for k in GK] + [f"{k}_r5" for k in ["spx","sox","usdjpy","nifty","us10y","oil"]] + ["vix_lvl","vix_chg"]
    on = align_to_jp(f[keep], [pd.Timestamp(today)])          # 今朝までに確定した海外データ
    for c in keep: p["on_" + c] = on[c].iloc[0]
    p["wd"] = p.date.dt.dayofweek; p["logval"] = np.log10(p.val20); p["S33c"] = pd.to_numeric(p.S33, errors="coerce"); p["is_rev"] = p.is_rev.astype(float)
    p["name"] = p.ticker.map(names)
    return p, last, on
def margin_note(tickers):
    """信用残（JPX日次PDF）と規制・日々公表の警告"""
    try:
        jpx_margin.update(); reg = jpx_margin.regulated(); mg = jpx_margin.latest(1)
        mg = mg.assign(ticker=mg.code.str[:4] + ".T").set_index("ticker")
    except Exception as ex:
        return {t: "" for t in tickers}
    out = {}
    for t in tickers:
        s = []
        if t in mg.index:
            r = mg.loc[t]; r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
            ratio = r.buy / r.sell if r.sell else float("inf")
            s.append(f"信用倍率{ratio:.1f}倍" if ratio != float("inf") else "売残なし")
            if r.buy_ratio is not None and r.buy_ratio == r.buy_ratio: s.append(f"買残/上場株{r.buy_ratio:.1f}%")
        if t in reg: s.append(f"⚠️{reg[t]}銘柄")
        out[t] = (" [" + " / ".join(s) + "]") if s else ""
    return out
def main():
    today = os.environ.get("RUN_DATE") or (dt.datetime.utcnow() + dt.timedelta(hours=9)).strftime("%Y-%m-%d")
    if today not in calendar(today, today):
        print("休場日", today); return
    state = json.load(open(STATE)) if os.path.exists(STATE) else {"positions": [], "history": []}
    if state.get("last_run") == today:
        print("実行済み"); return
    hist = json.load(open(HIST)) if os.path.exists(HIST) else []
    p, last, on = build_live_panel(today)
    booster = lgb.Booster(model_file=MODEL); F = booster.feature_name()
    p["score"] = booster.predict(p[F]); q = p[(p.val20 > P["min_val"]) & (p.vol20 < P["max_vol"])].sort_values("score", ascending=False)
    top_avg = float(q.score.head(P["k"]).mean())
    lines = [f"🌅 **朝の売買通知 {today}**（前日終値 {last:%m/%d} 基準）",
             f"前夜: S&P500 {on['spx_r1'].iloc[0]:+.2%} / 日経先物(CME) {on['nkd_r1'].iloc[0]:+.2%} / SOX {on['sox_r1'].iloc[0]:+.2%} / ドル円 {on['usdjpy_r1'].iloc[0]:+.2%} / VIX {on['vix_lvl'].iloc[0]:.1f}",
             f"週次モデル 上位3銘柄の予測損益 平均 {top_avg:+.2%}"]
    # ---- 売り判定（前日終値ベース → 寄付で売り）----
    import yfinance as yf
    closes = {r.ticker: r.close for r in p.itertuples()}
    from track import COST
    frames = {}
    for pos in state["positions"] + [h for h in state["history"] if h.get("exit_price") is None]:
        frames[pos["ticker"]] = None
    keep, sells = [], []
    bars_hist = load_bars(calendar((pd.Timestamp(today)-pd.Timedelta(days=40)).strftime("%Y-%m-%d"), today)[:-1])
    bars_hist["ticker"] = bars_hist.Code.str[:4] + ".T"; bars_hist["Date"] = pd.to_datetime(bars_hist.Date)
    fr = {t: g.set_index("Date").rename(columns={"AdjO":"Open","AdjL":"Low","AdjC":"Close"})[["Open","Low","Close"]].sort_index() for t, g in bars_hist[bars_hist.ticker.isin(frames)].groupby("ticker")}
    fill_prices(state, fr)
    stopped = []
    for pos in state["positions"]:
        g = fr.get(pos["ticker"]); ep = pos.get("entry_price")
        if g is None or ep is None: keep.append(pos); continue
        after = g[g.index > pd.Timestamp(pos["signal_date"])]; held = len(after); stop = ep * (1 - P["stop_loss"])
        hit = None
        for i, (d, r) in enumerate(after.iterrows()):          # 逆指値の約定チェック（窓開け時は寄付で約定）
            if i > 0 and r.Open <= stop: hit = (d, float(r.Open)); break
            if r.Low <= stop: hit = (d, stop); break
        if hit:
            ret = hit[1] / ep - 1 - COST; stopped.append((pos, ret))
            state["history"].append({**pos, "exit_date": hit[0].strftime("%Y-%m-%d"), "exit_price": hit[1], "ret": ret, "reason": "逆指値"}); continue
        pnl = float(after.Close.iloc[-1]) / ep - 1; tp = pos.get("tp", P["take_profit"])
        if pnl >= tp: sells.append((pos, pnl, f"利確(+{tp:.0%}到達)"))
        elif held >= P["max_hold"]: sells.append((pos, pnl, "保有10日"))
        else: pos["held"], pos["pnl"], pos["stop"] = held, pnl, stop; keep.append(pos)
    for pos, ret in stopped:
        lines.append(f"⛔ 逆指値で損切り済み {pos['ticker']} {pos.get('name','')} {ret:+.1%}")
    for pos, pnl, why in sells:
        lines.append(f"🔴 **寄付で売り** {pos['ticker']} {pos.get('name','')} {why} 前日終値時点 {pnl:+.1%}")
        state["history"].append({**pos, "exit_signal_date": last.strftime("%Y-%m-%d"), "reason": why})
    for pos in keep:
        if "pnl" in pos: lines.append(f"⚪ 保有中 {pos['ticker']} {pos.get('name','')} {pos['held']}日目 {pos['pnl']:+.1%}（逆指値 {pos['stop']:,.0f}円）")
    # ---- 買い判定（週1回・3銘柄）----
    # バックテストと同じく「週の最初の営業日の引け」で選び、翌営業日（通常は火曜）の寄付で買う
    wk = last.to_period("W")
    first_td = min(calendar(wk.start_time.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d")))
    is_buy_day = last.strftime("%Y-%m-%d") == first_td
    bought_this_week = any(pd.Timestamp(x["signal_date"]).to_period("W") == wk
                           for x in state["positions"] + state["history"] if x.get("strategy") not in ("crash", "sector"))
    weekly_on = os.environ.get("WEEKLY_MODEL", "1") != "0"
    held = {x["ticker"] for x in keep}
    if weekly_on and is_buy_day and not bought_this_week:
        picks = q[~q.ticker.isin(held)].head(P["k"])
        lines.append("🟢 **週次: 寄付で買い（各銘柄 資金の1/6目安）→ 約定後すぐ買値-10%に逆指値** / 終値+3%で翌朝売り / 最長10日")
        mn = margin_note(list(picks.ticker))
        for r in picks.itertuples():
            lines.append(f"・{r.ticker} {r.name} 前日終値{r.close:,.0f} 予測{r.score:+.2%}{mn[r.ticker]} https://kabutan.jp/stock/news?code={r.ticker[:4]}")
            keep.append({"ticker": r.ticker, "name": r.name, "signal_date": last.strftime("%Y-%m-%d"), "buy_date": today, "tp": P["take_profit"], "strategy": "weekly"})
    elif weekly_on: lines.append("週次: 今週は購入済み" if bought_this_week else "週次: 買いは週の2営業日目（通常は火曜）の寄付")
    # ---- 暴落反発ルール（20年検証済み・年数回）----
    etf = bars_hist[bars_hist.Code == "13210"].set_index("Date").AdjC.sort_index()   # 日経225連動ETF(1321)をJ-Quantsから（Yahooの^N225は欠損・遅延あり）
    n225_r1 = float(etf.pct_change().get(last, np.nan))
    held = {x["ticker"] for x in keep}
    cands = []
    if p.c_f15max10.iloc[0] > 0.05 and p.c_brdmin10.iloc[0] < 0.30 and n225_r1 > 0.015:     # 市場全体の暴落反発
        c = p[(p.rk_val <= 400) & (p.val20 > 3e8) & (p.d_ma25 < -0.20)].sort_values("d_ma25").head(5); cands.append(c.assign(why="市場暴落反発"))
    u = p[(p.val20 > 3e8) & p.S33.notna() & (p.S33 != "9999")].copy()                         # 業種の急落反発
    g = u.groupby("S33"); u["sec_d25"] = g.d_ma25.transform("median"); u["sec_r1"] = g.r1.transform("median"); u["sec_n"] = g.d_ma25.transform("size")
    sec = u[(u.sec_n >= 8) & (u.sec_d25 < -0.08) & (u.sec_r1 > 0.03) & (u.d_ma25 < -0.15)].sort_values("d_ma25").head(3)
    if len(sec): cands.append(sec.assign(why="業種急落反発"))
    if cands:
        c = pd.concat(cands).drop_duplicates("ticker"); c = c[~c.ticker.isin(held)]
        if len(c):
            lines.append("🚨 **反発シグナル（寄付で買い・各 資金の1/10目安）** 約定後 買値-10%に逆指値 / 終値+3%で翌朝売り / 最長10日")
            mn = margin_note(list(c.ticker))
            for r in c.itertuples():
                lines.append(f"・[{r.why}] {r.ticker} {r.name} 25日線乖離{r.d_ma25:+.1%}{mn[r.ticker]} https://kabutan.jp/stock/news?code={r.ticker[:4]}")
                keep.append({"ticker": r.ticker, "name": r.name, "signal_date": last.strftime("%Y-%m-%d"), "buy_date": today, "tp": 0.03, "strategy": "crash" if r.why == "市場暴落反発" else "sector"})
    try:
        from jq_fetch import get as jqget
        it = pd.DataFrame(jqget("equities/investor-types", **{"from": (pd.Timestamp(today) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")}))
        it = it[it.Section == "TokyoNagoya"].sort_values("PubDate").iloc[-1]
        lines.append(f"投資部門別({it.StDate}〜{it.EnDate}): 外国人 {it.FrgnBal/1e5:+,.0f}億円 / 個人 {it.IndBal/1e5:+,.0f}億円 / 信託銀行 {it.TrstBnkBal/1e5:+,.0f}億円 / 事業法人 {it.BusCoBal/1e5:+,.0f}億円（参考）")
    except Exception as ex: print("investor types failed", ex)
    lines.append(f"市場: 25日線上の銘柄比率(10日最小) {p.c_brdmin10.iloc[0]:.0%} / 投げ売り比率(10日最大) {p.c_f15max10.iloc[0]:.1%} / 日経 {n225_r1:+.2%}")
    try: jpx_margin.update()          # 信用残の履歴を毎日蓄積（将来の検証用）
    except Exception as ex: print("margin update failed", ex)
    state["positions"] = keep; state["last_run"] = today
    lines += summary(state)
    hist.append(top_avg)
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump(state, open(STATE, "w"), ensure_ascii=False, indent=1); json.dump(hist, open(HIST, "w"))
    discord("\n".join(lines))
if __name__ == "__main__":
    main()
