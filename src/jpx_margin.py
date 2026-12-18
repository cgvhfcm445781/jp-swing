"""JPX 銘柄別信用取引残高（日次PDF）を取り込み state/margin/YYYYMMDD.parquet に蓄積
JPXのサイトには直近5営業日分しか残らないため、毎日実行して履歴を作る"""
import os, re, io, requests, pandas as pd, pdfplumber
BASE = "https://www.jpx.co.jp"
OUT = os.path.join(os.path.dirname(__file__), "..", "state", "margin")
def num(s):
    if s is None: return None
    s = str(s).replace(",", "").replace(" ", "")
    neg = s.startswith("▲"); s = s.lstrip("▲").rstrip("%")
    try: v = float(s)
    except ValueError: return None
    return -v if neg else v
def parse(pdf_bytes):
    rows = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for pg in pdf.pages:
            for t in pg.extract_tables():
                for r in t:
                    if len(r) >= 12 and r[5] and str(r[5]).startswith("株数") and r[3]:
                        rows.append(dict(code=str(r[3]).strip(), sell=num(r[6]), sell_chg=num(r[7]), sell_ratio=num(r[8]),
                                         buy=num(r[9]), buy_chg=num(r[10]), buy_ratio=num(r[11])))
    return pd.DataFrame(rows)
def update():
    os.makedirs(OUT, exist_ok=True)
    html = requests.get(f"{BASE}/markets/statistics-equities/margin/01.html", timeout=60).text
    new = []
    for path in sorted(set(re.findall(r'/markets/statistics-equities/margin/[^"]+?(\d{8})_mtall\.pdf', html))):
        pass
    for m in re.finditer(r'href="(/markets/statistics-equities/margin/[^"]+?(\d{8})_mtall\.pdf)"', html):
        url, d = m.group(1), m.group(2); f = os.path.join(OUT, f"{d}.parquet")
        if os.path.exists(f): continue
        df = parse(requests.get(BASE + url, timeout=120).content); df["date"] = d
        if len(df): df.to_parquet(f); new.append((d, len(df)))
    return new
def latest(n=30):
    fs = sorted(os.listdir(OUT))[-n:] if os.path.exists(OUT) else []
    return pd.concat([pd.read_parquet(os.path.join(OUT, f)) for f in fs]) if fs else pd.DataFrame()
def regulated():
    """日々公表銘柄・規制銘柄（mtdaily.xlsx の銘柄欄の記号）"""
    html = requests.get(f"{BASE}/markets/statistics-equities/margin/index.html", timeout=60).text
    m = re.search(r'href="(/markets/statistics-equities/margin/[^"]+mtdaily\.xlsx)"', html)
    if not m: return {}
    d = pd.read_excel(io.BytesIO(requests.get(BASE + m.group(1), timeout=60).content), header=None, dtype=str)
    out = {}
    for r in d.itertuples(index=False):
        cells = [str(c) for c in r if str(c) != "nan"]
        code = next((c for c in cells if re.fullmatch(r"[0-9A-Z]{4}0", c)), None)
        if code: out[code[:4] + ".T"] = "規制" if any(c.strip().startswith("規") for c in cells) else "日々公表"
    return out
if __name__ == "__main__":
    print(update()); r = regulated(); print(len(r), list(r.items())[:5])
    l = latest(); print(l.shape); print(l.head())
