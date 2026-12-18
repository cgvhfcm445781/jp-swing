"""適時開示タイトル → 開示後の寄付で買った場合の成績（利確3%/損切り10%/最長10日 ほか）"""
import sys, glob; sys.path.insert(0, "src")
import pandas as pd, numpy as np
CATS = {
 "自社株買い": r"自己株式(の)?取得に係る事項の決定|自己株式の取得及び.*公開買付",
 "自社株消却": r"自己株式の消却",
 "上方修正": r"上方修正",
 "下方修正": r"下方修正",
 "増配": r"増配|配当予想の修正.*増|記念配当",
 "株式分割": r"株式分割",
 "優待新設拡充": r"株主優待.*(新設|拡充|導入|変更)",
 "資本業務提携": r"資本業務提携|業務提携",
 "公募増資": r"公募|売出し|第三者割当|新株予約権.*発行",
 "TOB実施(他社株)": r"株式等に対する公開買付けの開始",
 "TOB賛同(対象)": r"公開買付けに関する意見表明|賛同",
 "上場市場変更": r"市場区分の変更|上場市場の変更|プライム市場への",
 "受注・契約": r"受注|契約締結",
}
def load_tdnet():
    t = pd.concat([pd.read_parquet(f) for f in glob.glob("data/tdnet/*.parquet")], ignore_index=True)
    t = t.dropna(subset=["pubdate"]); t["pub"] = pd.to_datetime(t.pubdate)
    t["ticker"] = t.company_code.astype(str).str[:4] + ".T"
    t = t[t.company_code.astype(str).str[4] == "0"]
    return t
def tag(t):
    for k, rx in CATS.items(): t[k] = t.title.str.contains(rx, regex=True)
    return t
def attach(ev, p):
    """シグナル行の日付 = 開示内容を知ったうえで翌営業日寄付で買える最後の取引日
       15:30以降の開示→当日 / 場中→当日 / 9:00前→前営業日"""
    ev = ev.copy()
    pre = ev.pub.dt.hour < 9
    ev["key"] = np.where(pre, (ev.pub.dt.normalize() - pd.Timedelta(seconds=1)), ev.pub.dt.normalize() + pd.Timedelta(hours=23))
    ev["key"] = pd.to_datetime(ev.key).astype("datetime64[ns]")
    p = p.sort_values("date"); ev = ev.sort_values("key")
    return pd.merge_asof(ev, p, left_on="key", right_on="date", by="ticker", direction="backward", tolerance=pd.Timedelta(days=5)).dropna(subset=["date"])
if __name__ == "__main__":
    t = tag(load_tdnet()); print("開示件数", len(t), t.pub.min(), t.pub.max())
    p = pd.read_parquet("data/jq_panel.parquet", columns=["ticker","date","x3","s3_10","s5_10","s8_10","xhold10","val20","r1","r5","d_ma25","atr"])
    p["date"] = p.date.astype("datetime64[ns]")
    rows = []
    for k in CATS:
        ev = t[t[k]].drop_duplicates(["ticker", "pubdate"])
        m = attach(ev, p); m = m[m.val20 > 1e8]
        if len(m) < 20: continue
        m = m.drop_duplicates(["ticker", "date"])
        for r in ["xhold10", "x3", "s3_10", "s5_10", "s8_10"]:
            v = m[r].dropna()
            rows.append(dict(cat=k, rule=r, n=len(v), win=(v > 0).mean(), mean=v.mean(), worst=v.min()))
    R = pd.DataFrame(rows); pd.set_option("display.width", 200)
    print(R.pivot_table(index="cat", columns="rule", values=["win", "mean"]).round(3).to_string())
    print(R[R.rule == "s3_10"][["cat", "n"]].to_string(index=False))
    t.to_parquet("data/tdnet_all.parquet")
