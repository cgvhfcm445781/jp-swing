import sys; sys.path.insert(0,"src")
import pandas as pd, numpy as np
from exitvec import add_exit_returns
def attach(e, p):
    """e: events, p: panel(ticker,date,...) → 開示後最初の取引日に反応日、反応日の終値で判断し翌寄付で買う"""
    e = e.copy(); e["ticker"] = e.code + ".T"
    e = e[np.isfinite(e.rev_op.fillna(0)) & np.isfinite(e.yoy_op.fillna(0))]
    # 反応日: 引け後開示→翌営業日 / 場中→当日（簡便にDiscDate+1暦日以降の最初の営業日 or 当日）
    e["react_from"] = np.where(e.after_close, e.dt + pd.Timedelta(days=1), e.dt)
    e["react_from"] = pd.to_datetime(e.react_from).astype("datetime64[ns]"); p = p.copy(); p["date"] = p.date.astype("datetime64[ns]")
    e = e.sort_values("react_from"); p = p.sort_values("date")
    m = pd.merge_asof(e, p, left_on="react_from", right_on="date", by="ticker", direction="forward", tolerance=pd.Timedelta(days=6))
    return m.dropna(subset=["date"])
if __name__ == "__main__":
    e = pd.read_parquet("data/events.parquet")
    p = pd.read_parquet("data/panel3.parquet")[["ticker","date","r1","gap","clv","vratio","d_ma25","d_ma75","rsi14","atr","x3","x4","x5","xhold10","turnover"]]
    p["date"] = p.date.astype("datetime64[ns]"); e["react_from"] = 0
    m = attach(e, p); print(len(m))
    def show(lab, s):
        if len(s) < 20: print(f"{lab:45s} n={len(s)}"); return
        print(f"{lab:45s} n={len(s):5d} hold10 win={(s.xhold10>0).mean():.2f} m={s.xhold10.mean():+.4f} | x3 win={(s.x3>0).mean():.2f} m={s.x3.mean():+.4f} | x5 win={(s.x5>0).mean():.2f} m={s.x5.mean():+.4f}")
    show("all events", m)
    show("rev_op>10%", m[m.rev_op>0.10]); show("rev_op>30%", m[m.rev_op>0.30]); show("rev_op<-10%", m[m.rev_op<-0.10])
    show("yoy_op>50%", m[m.yoy_op>0.5]); show("prog>0.8 (Q3)", m[(m.per=="3Q")&(m.prog>0.85)])
    show("guide_g>30%", m[m.guide_g>0.3])
    for g in [0.0, 0.02, 0.04]:
        show(f"rev_op>10% & react r1>{g:.0%}", m[(m.rev_op>0.10)&(m.r1>g)])
        show(f"rev_op>10% & react r1>{g:.0%} & clv>.7", m[(m.rev_op>0.10)&(m.r1>g)&(m.clv>0.7)])
        show(f"yoy>50% & react r1>{g:.0%} & clv>.7", m[(m.yoy_op>0.5)&(m.r1>g)&(m.clv>0.7)])
    show("react r1>5% & vratio>3 (any event)", m[(m.r1>0.05)&(m.vratio>3)])
    show("react r1<-5% (any event)", m[(m.r1<-0.05)])
    show("react r1<-5% & rev_op>=0", m[(m.r1<-0.05)&(m.rev_op>=0)])
    m.to_parquet("data/event_panel_yf.parquet")
