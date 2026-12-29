"""J-Quants V2 の一括CSV(bulk)で日足・決算・銘柄マスタを取得(再開可能)"""
import os, sys, time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
B = "https://api.jquants.com/v2/"; H = {"x-api-key": os.environ.get("JQUANTS_API_KEY", "proxy-injected")}
def api(p, **q):
    for a in range(8):
        r = requests.get(B + p, params=q, headers=H, timeout=60)
        if r.status_code in (429, 500, 502, 503): time.sleep(20); continue
        return r.json()
    raise RuntimeError(p)
def one(kf):
    k, key = kf; f = f"data/bulk/{k}/{key.split('/')[-1]}"
    if os.path.exists(f): return 0
    time.sleep(1); j = api("bulk/get", key=key); u = j.get("url") or j["data"][0]["url"]
    r = requests.get(u, timeout=120); r.raise_for_status()
    open(f + ".tmp", "wb").write(r.content); os.replace(f + ".tmp", f); return 1
for k, ep in [("bars", "/equities/bars/daily"), ("fins", "/fins/summary"), ("master", "/equities/master")]:
    os.makedirs(f"data/bulk/{k}", exist_ok=True)
    j = api("bulk/list", endpoint=ep)
    if "data" not in j: print(k, j); continue
    ks = [(k, x["Key"]) for x in j["data"]]
    try:
        with ThreadPoolExecutor(2) as ex: n = sum(ex.map(one, ks))
        print(k, len(ks), "files, new", n, ks[0][1], ks[-1][1], flush=True)
    except Exception as e: print("ERR", k, str(e).split("?")[0][:200], flush=True)
