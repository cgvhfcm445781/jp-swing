"""通知通りに売買した場合の成績（約定=通知翌営業日の寄付、コスト0.2%控除）"""
import pandas as pd, numpy as np
COST = 0.002
def next_open(g, date_str):
    after = g[g.index > pd.Timestamp(date_str)]
    return (float(after["Open"].iloc[0]), after.index[0].strftime("%Y-%m-%d")) if len(after) else (None, None)
def fill_prices(state, frames):
    """未確定の買値・売値を実際の寄付値で埋める"""
    for pos in state["positions"] + state["history"]:
        g = frames.get(pos["ticker"])
        if g is None: continue
        if pos.get("entry_price") is None:
            pos["entry_price"], pos["entry_date"] = next_open(g, pos["signal_date"])
        if "exit_signal_date" in pos and pos.get("exit_price") is None:
            pos["exit_price"], pos["exit_date"] = next_open(g, pos["exit_signal_date"])
            if pos["exit_price"] and pos.get("entry_price"):
                pos["ret"] = pos["exit_price"] / pos["entry_price"] - 1 - COST
NAMES = {"weekly": "週次", "crash": "市場暴落反発", "sector": "業種急落反発"}
def _line(label, r, start):
    return (f"{label}（{start}〜 確定{len(r)}件）: 勝率 {(r>0).mean():.0%} / 平均 {r.mean():+.2%} / 合計 {r.sum():+.1%} / 最大損失 {r.min():+.1%}")
def summary(state):
    done = [h for h in state["history"] if h.get("ret") is not None]
    lines = []
    if done:
        r = np.array([h["ret"] for h in done]); start = min(h["entry_date"] for h in done)
        lines.append("📈 **通知通り売買した場合の成績** " + _line("全体", r, start))
        for k, nm in NAMES.items():
            d = [h for h in done if h.get("strategy", "weekly") == k]
            if d: lines.append("　" + _line(nm, np.array([h["ret"] for h in d]), min(h["entry_date"] for h in d)))
        lines.append("　直近: " + " ".join(f"{h['ticker']}{h['ret']:+.1%}" for h in done[-5:]))
    else:
        lines.append("📈 通知通り売買した場合の成績: 確定トレードはまだありません")
    op = [p for p in state["positions"] if p.get("pnl") is not None]
    if op: lines.append(f"　保有中 {len(op)}銘柄 含み損益平均 {np.mean([p['pnl'] for p in op]):+.2%}")
    return lines
