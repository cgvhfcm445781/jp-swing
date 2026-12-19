"""適時開示の差分取得（GitHub Actionsのキャッシュ data/tdnet を利用）"""
import os, time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
COLS = ["id","pubdate","company_code","company_name","title"]
def _one(d):
    f = f"data/tdnet/{d:%Y%m%d}.parquet"
    for a in range(4):
        try:
            j = requests.get(f"https://webapi.yanoshin.jp/webapi/tdnet/list/{d:%Y%m%d}.json?limit=5000", timeout=60).json(); break
        except Exception: time.sleep(5 * (a + 1))
    else: return
    rows = [it["Tdnet"] for it in j.get("items", []) if "Tdnet" in it]
    pd.DataFrame(rows, columns=COLS).to_parquet(f)
def update(today, days=420):
    os.makedirs("data/tdnet", exist_ok=True)
    ds = pd.bdate_range(pd.Timestamp(today) - pd.Timedelta(days=days), pd.Timestamp(today))
    todo = [d for d in ds if not os.path.exists(f"data/tdnet/{d:%Y%m%d}.parquet") or d >= pd.Timestamp(today) - pd.Timedelta(days=3)]
    with ThreadPoolExecutor(3) as ex: list(ex.map(_one, todo))
    return len(todo)
