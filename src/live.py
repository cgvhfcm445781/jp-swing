"""毎営業日 引け後に実行: シグナル判定 → 保有管理 → Discord通知
ルール（バックテスト src/final.py と同一）:
  [市場] 直近10営業日に「25日線-15%超乖離の銘柄比率」が5%超 かつ 直近10日の騰落(25日線上の比率)最小値が30%未満
         かつ 当日の日経平均が+1.5%超の反発
  [個別] 25日線乖離 -20%未満、20日平均売買代金3億円超 → 乖離が深い順に最大5銘柄
  [執行] 翌営業日の寄付で買い / 終値が買値+4%以上になった翌朝寄付で売り / 10営業日経過で翌朝寄付で売り
"""
import os, sys, json, time, logging, datetime as dt
import numpy as np, pandas as pd, requests, yfinance as yf
sys.path.insert(0, os.path.dirname(__file__)); from universe import TICKERS
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
P = dict(panic_window=10, panic_frac=0.05, breadth_max=0.30, n225_up=0.015, stock_d25=-0.20,
         max_per_day=5, take_profit=0.04, max_hold=10, min_turnover=3e8)
STATE = os.path.join(os.path.dirname(__file__), "..", "state", "positions.json")
BAD_WORDS = ["下方修正", "特別損失", "減損", "不適切", "不正", "調査委員会", "上場廃止", "債務超過", "継続企業",
             "監理銘柄", "特別注意", "業務停止", "行政処分", "訴訟", "延期", "赤字", "無配", "減配", "希薄化", "公募", "第三者割当"]

def download(tickers, period="2y"):
    frames = {}
    for i in range(0, len(tickers), 50):
        b = tickers[i:i+50]
        for attempt in range(3):
            try:
                d = yf.download(b, period=period, progress=False, auto_adjust=True, group_by="ticker", threads=True); break
            except Exception: time.sleep(5)
        for t in b:
            try:
                x = d[t].dropna(how="all")
                if len(x) > 60: frames[t] = x
            except Exception: pass
        time.sleep(1)
    return frames

def compute(frames, n225):
    rows = []
    for t, g in frames.items():
        c, v = g["Close"], g["Volume"]
        rows.append(pd.DataFrame({"date": g.index, "ticker": t, "open": g["Open"].values, "close": c.values,
            "d_ma25": (c/c.rolling(25).mean()-1).values, "r1": c.pct_change().values, "turnover": (c*v).rolling(20).mean().values}))
    p = pd.concat(rows, ignore_index=True).dropna(subset=["d_ma25"])
    day = pd.DataFrame({"breadth25": p.groupby("date").d_ma25.apply(lambda x: (x > 0).mean())})
    q = p[(p.turnover > P["min_turnover"]) & (p.r1.abs() < 0.5)]
    day["f15"] = q.groupby("date").d_ma25.apply(lambda x: (x < -0.15).mean())
    day["f15max"] = day.f15.rolling(P["panic_window"]).max()
    day["brdmin"] = day.breadth25.rolling(10).min()
    day["n225_r1"] = n225.pct_change().reindex(day.index) if not isinstance(n225, tuple) else \
        n225[0].pct_change().combine_first(n225[1].pct_change()).reindex(day.index)  # ^N225欠損日はETF(1321)で代用
    day["signal_day"] = (day.f15max > P["panic_frac"]) & (day.brdmin < P["breadth_max"]) & (day.n225_r1 > P["n225_up"])
    return p, q, day

def candidates(q, day, date, exclude=()):
    if not bool(day.loc[date, "signal_day"]): return pd.DataFrame()
    c = q[(q.date == date) & (q.d_ma25 < P["stock_d25"]) & (~q.ticker.isin(exclude))]
    return c.sort_values("d_ma25").head(P["max_per_day"])

def tdnet_titles(code, limit=8):
    """適時開示タイトル（非公式API: やのしん TDnet WEB-API）。失敗時は空リスト"""
    try:
        r = requests.get(f"https://webapi.yanoshin.jp/webapi/tdnet/list/{code}.json?limit={limit}", timeout=10)
        items = r.json().get("items", [])
        return [(it["Tdnet"]["pubdate"][:10], it["Tdnet"]["title"]) for it in items if "Tdnet" in it]
    except Exception:
        return []

def discord(msg):
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    print(msg)
    if not url: return
    for chunk in [msg[i:i+1900] for i in range(0, len(msg), 1900)]:
        requests.post(url, json={"content": chunk}, timeout=15); time.sleep(1)

def main():
    state = json.load(open(STATE)) if os.path.exists(STATE) else {"positions": [], "history": []}
    frames = download(TICKERS)
    ix = yf.download(["^N225", "1321.T"], period="2y", progress=False, auto_adjust=True)["Close"]
    n225 = (ix["^N225"].dropna(), ix["1321.T"].dropna())
    p, q, day = compute(frames, n225)
    today = day.index.max(); dstr = today.strftime("%Y-%m-%d")
    if state.get("last_run") == dstr:
        print("already processed", dstr); return
    lines = [f"📊 **逆張りスイング通知 {dstr}**",
             f"日経平均 {day.n225_r1.iloc[-1]:+.2%} / 25日線上の銘柄比率 {day.breadth25.iloc[-1]:.0%}（10日最小 {day.brdmin.iloc[-1]:.0%}）"
             f" / 25日線-15%乖離比率 {day.f15.iloc[-1]:.1%}（10日最大 {day.f15max.iloc[-1]:.1%}）"]
    # ---- 保有ポジションの管理 ----
    keep, sells = [], []
    for pos in state["positions"]:
        g = frames.get(pos["ticker"])
        if g is None: keep.append(pos); continue
        after = g[g.index > pd.Timestamp(pos["signal_date"])]
        if len(after) == 0: keep.append(pos); continue
        pos["entry_price"] = float(after["Open"].iloc[0]); held = len(after); last = float(after["Close"].iloc[-1])
        pnl = last/pos["entry_price"]-1
        if pnl >= P["take_profit"]: sells.append((pos, pnl, "利確"))
        elif held >= P["max_hold"]: sells.append((pos, pnl, "期限"))
        else: pos["held"] = held; pos["pnl"] = pnl; keep.append(pos)
    for pos, pnl, why in sells:
        lines.append(f"🔴 **売り（明朝寄付）** {pos['ticker']} 理由:{why} 現在{pnl:+.1%}（買値 {pos['entry_price']:.0f}）")
        state["history"].append({**pos, "exit_signal_date": dstr, "pnl_at_signal": pnl, "reason": why})
    for pos in keep:
        if "pnl" in pos: lines.append(f"⚪ 保有中 {pos['ticker']} {pos['held']}日目 {pos['pnl']:+.1%}")
    # ---- 新規シグナル ----
    cand = candidates(q, day, today, exclude=[x["ticker"] for x in keep])
    if len(cand):
        lines.append("🟢 **買いシグナル（明朝寄付で買い・1銘柄=資金の1/5目安）**")
        for _, r in cand.iterrows():
            code = r.ticker.replace(".T", ""); titles = tdnet_titles(code)
            bad = [f"{d} {t}" for d, t in titles if any(w in t for w in BAD_WORDS)]
            warn = ("\n  ⚠️ 悪材料の可能性: " + " / ".join(bad[:3])) if bad else ""
            lines.append(f"・{r.ticker} 終値{r.close:.0f} 25日線乖離{r.d_ma25:+.1%}  https://kabutan.jp/stock/news?code={code}{warn}")
            keep.append({"ticker": r.ticker, "signal_date": dstr, "close_at_signal": float(r.close)})
        lines.append("※ 個別の悪材料（不正・業績下方修正・増資など）による急落は見送り推奨")
    elif not sells:
        lines.append("シグナルなし（暴落後の反発局面のみ発生: 年3〜5回程度）")
    state["positions"] = keep; state["last_run"] = dstr
    os.makedirs(os.path.dirname(STATE), exist_ok=True); json.dump(state, open(STATE, "w"), ensure_ascii=False, indent=1)
    quiet = os.environ.get("NOTIFY_ONLY_ON_SIGNAL") == "1" and not len(cand) and not sells
    if not quiet: discord("\n".join(lines))

if __name__ == "__main__":
    main()
