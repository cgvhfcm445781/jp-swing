"""J-Quants v2: 日付ごとに全銘柄の日足・決算サマリーを取得（APIキーはx-api-keyヘッダ。環境変数JQUANTS_API_KEY）"""
import os, sys, time, requests, pandas as pd
KEY = os.environ.get("JQUANTS_API_KEY", "proxy-injected")
BASE = "https://api.jquants.com/v2/"
def get(path, **params):
    out, pk = [], None
    while True:
        if pk: params["pagination_key"] = pk
        for a in range(8):
            try:
                r = requests.get(BASE + path, params=params, headers={"x-api-key": KEY}, timeout=60)
            except requests.exceptions.RequestException:
                time.sleep(10 * (a + 1)); continue
            if r.status_code == 429 or r.status_code >= 500: time.sleep(5 * (a + 1)); continue
            break
        j = r.json()
        if "data" not in j: raise RuntimeError(f"{path} {params}: {j}")
        out += j["data"]; pk = j.get("pagination_key")
        if not pk: return out
def trading_days(start, end):
    t = get("indices/bars/daily/topix", **{"from": start, "to": end})
    return [x["Date"] for x in t]
if __name__ == "__main__":
    kind = sys.argv[1]; start = sys.argv[2] if len(sys.argv) > 2 else "2021-12-20"
    days = trading_days(start, pd.Timestamp.today().strftime("%Y-%m-%d"))
    d = f"data/jq/{kind}"; os.makedirs(d, exist_ok=True)
    for i, day in enumerate(days):
        f = f"{d}/{day}.parquet"
        if os.path.exists(f): continue
        rows = get("equities/bars/daily" if kind == "bars" else "fins/summary", date=day)
        pd.DataFrame(rows).to_parquet(f)
        if i % 50 == 0: print(kind, day, len(rows), flush=True)
    print("done", kind)
