"""過去の適時開示タイトル（やのしん TDnet WEB-API）を日付ごとに取得"""
import os, time, json, requests, pandas as pd
os.makedirs("data/tdnet", exist_ok=True)
days = pd.bdate_range("2021-12-20", pd.Timestamp.today())
import sys
order = sys.argv[1] if len(sys.argv) > 1 else "rev"
seq = days[::-1] if order == "rev" else (days if order == "fwd" else list(days[len(days)//2:]) )
for d in seq:
    f = f"data/tdnet/{d:%Y%m%d}.parquet"
    if os.path.exists(f): continue
    for a in range(5):
        try:
            r = requests.get(f"https://webapi.yanoshin.jp/webapi/tdnet/list/{d:%Y%m%d}.json?limit=5000", timeout=60); j = r.json(); break
        except Exception: time.sleep(10 * (a + 1))
    else: continue
    rows = [it["Tdnet"] for it in j.get("items", []) if "Tdnet" in it]
    pd.DataFrame(rows, columns=["id","pubdate","company_code","company_name","title"]).to_parquet(f) if rows else pd.DataFrame(columns=["id","pubdate","company_code","company_name","title"]).to_parquet(f)
    time.sleep(1.0)
print("done")
