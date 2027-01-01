"""EDINET 大量保有報告書(350)・変更報告書(360) の取得（GitHub Actions で実行し、結果をリポジトリに保存）
  1) 日ごとの書類一覧 → data/edinet/lh_list.parquet
  2) 各書類のCSV(type=5)から 発行会社コード・保有割合(今回/前回)・保有目的 等 → data/edinet/lh_rows.parquet
  キーは環境変数 EDINET_API_KEY（無ければ プロキシが付けるヘッダーに任せる）。EDINET_BUDGET_MIN 分で打ち切り、次回は続きから。
"""
import os, io, sys, time, zipfile, datetime as dt
import pandas as pd, requests
BASE = "https://api.edinet-fsa.go.jp/api/v2"
KEY = os.environ.get("EDINET_API_KEY", "")
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "edinet"); os.makedirs(OUT, exist_ok=True)
LIST, DONE, ROWS = [os.path.join(OUT, f) for f in ("lh_list.parquet", "list_done.txt", "lh_rows.parquet")]
T_END = time.time() + float(os.environ.get("EDINET_BUDGET_MIN", "300")) * 60
ELEMS = ("SecurityCodeOfIssuer", "NameOfIssuer", "HoldingRatioOfShareCertificatesEtc", "PurposeOfHolding",
         "TotalNumberOfStocksEtcHeld", "DateWhenFilingRequirementFirstArose", "NameOfFiler", "Name")
S = requests.Session()
def get(url, **params):
    if KEY: params["Subscription-Key"] = KEY
    for i in range(5):
        try:
            r = S.get(url, params=params, timeout=60)
            if r.status_code in (401, 403) or (r.content[:1] == b"{" and '"StatusCode"' in r.text[:40]):
                sys.exit(f"EDINETエラー（キー未設定・無効の可能性）: {r.text[:200]}")
            if r.status_code == 200: return r
        except requests.RequestException: pass
        time.sleep(2 + 3 * i)
    return None
def fetch_lists(start="2021-11-01"):
    done = set(open(DONE).read().split()) if os.path.exists(DONE) else set()
    old = pd.read_parquet(LIST) if os.path.exists(LIST) else pd.DataFrame()
    new = []; today = dt.date.today()
    d = dt.date.fromisoformat(start)
    while d <= today and time.time() < T_END:
        s = d.isoformat()
        if s not in done or d >= today - dt.timedelta(days=3):
            r = get(f"{BASE}/documents.json", date=s, type=2)
            j = r.json() if r is not None else {}
            if str(j.get("metadata", {}).get("status")) == "200":
                res = j.get("results") or []
                new += [x for x in res if x.get("docTypeCode") in ("350", "360")]
                if d < today - dt.timedelta(days=3): done.add(s)
            time.sleep(0.2)
        d += dt.timedelta(days=1)
    if new:
        df = pd.concat([old, pd.DataFrame(new).astype(str)], ignore_index=True).drop_duplicates("docID", keep="last")
        df.to_parquet(LIST, index=False); print("一覧", len(df), "件")
    open(DONE, "w").write("\n".join(sorted(done)))
def parse_zip(b, doc):
    rows = []
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        for n in z.namelist():
            if not n.endswith(".csv"): continue
            t = pd.read_csv(io.BytesIO(z.read(n)), sep="\t", encoding="utf-16", dtype=str)
            t.columns = [c.strip() for c in t.columns]
            ecol, vcol = t.columns[0], t.columns[-1]; ccol = t.columns[2] if len(t.columns) > 2 else None
            m = t[ecol].fillna("").str.contains("|".join(ELEMS))
            for r in t[m].itertuples(index=False):
                rows.append({"docID": doc, "element": r[0], "context": r[2] if ccol else "", "value": r[-1]})
    return rows
def fetch_docs():
    if not os.path.exists(LIST): return
    L = pd.read_parquet(LIST); L = L[L.csvFlag == "1"]
    old = pd.read_parquet(ROWS) if os.path.exists(ROWS) else pd.DataFrame(columns=["docID", "element", "context", "value"])
    have = set(old.docID); todo = [d for d in L.sort_values("submitDateTime").docID if d not in have]
    print("CSV 未取得", len(todo), "件"); new = []; n = 0
    for doc in todo:
        if time.time() > T_END: break
        r = get(f"{BASE}/documents/{doc}", type=5)
        if r is not None and r.content[:2] == b"PK":
            try: rows = parse_zip(r.content, doc)
            except Exception as e: rows = []
            new += rows or [{"docID": doc, "element": "_empty", "context": "", "value": ""}]
        n += 1; time.sleep(0.15)
        if n % 500 == 0:
            pd.concat([old, pd.DataFrame(new)]).to_parquet(ROWS, index=False); print(n, "件処理")
    if new: pd.concat([old, pd.DataFrame(new)], ignore_index=True).to_parquet(ROWS, index=False)
    print("今回", n, "件 / 残り", len(todo) - n, "件")
if __name__ == "__main__":
    fetch_lists(); fetch_docs()
