"""J-Quants差分取得（GitHub Actionsのキャッシュに data/jq を保存）"""
import os, sys, glob, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from jq_fetch import get
def calendar(start, end):
    c = pd.DataFrame(get("markets/calendar", **{"from": start, "to": end}))
    return c[c.HolDiv == "1"].Date.tolist()
def update(kind, days):
    d = f"data/jq/{kind}"; os.makedirs(d, exist_ok=True)
    todo = [x for x in days if not os.path.exists(f"{d}/{x}.parquet")]
    def one(x):
        rows = get("equities/bars/daily" if kind == "bars" else "fins/summary", date=x)
        if rows or kind == "fins": pd.DataFrame(rows).to_parquet(f"{d}/{x}.parquet")
    with ThreadPoolExecutor(4) as ex: list(ex.map(one, todo))
    return len(todo)
def load_bars(days):
    fs = [f"data/jq/bars/{x}.parquet" for x in days if os.path.exists(f"data/jq/bars/{x}.parquet")]
    return pd.concat([pd.read_parquet(f, columns=["Date","Code","AdjO","AdjH","AdjL","AdjC","AdjVo","Va"]) for f in fs])
def load_fins():
    return pd.concat([pd.read_parquet(f) for f in glob.glob("data/jq/fins/*.parquet") if os.path.getsize(f) > 0], ignore_index=True)
