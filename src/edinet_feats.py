"""EDINET 大量保有報告書 → イベント表（発行会社・保有割合の変化・目的の分類・利用可能日）"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
D = os.path.join(os.path.dirname(__file__), "..", "data", "edinet")
def purpose_cat(s):
    s = s if isinstance(s, str) else ""
    if any(k in s for k in ["重要提案", "提言", "株主提案", "助言", "経営陣との対話", "エンゲージメント"]): return "activist"
    if any(k in s for k in ["商品在庫", "ディーリング", "証券業務", "レンディング", "商品有価証券", "トレーディング"]): return "broker"
    if any(k in s for k in ["政策投資", "取引関係", "業務提携", "資本提携", "安定株主"]): return "policy"
    if any(k in s for k in ["経営参加", "支配", "子会社化", "経営権"]): return "control"
    if any(k in s for k in ["投資信託", "一任", "信託財産", "顧客", "運用"]): return "fund"
    if "純投資" in s: return "pure"
    return "other"
def build():
    L = pd.read_parquet(os.path.join(D, "lh_list.parquet")); R = pd.read_parquet(os.path.join(D, "lh_rows.parquet"))
    R["el"] = R.element.str.replace(r"^.*:", "", regex=True)
    tot = R[R.context.fillna("").eq("FilingDateInstant")]
    piv = tot.pivot_table(index="docID", columns="el", values="value", aggfunc="first")
    one = R[R.context.fillna("").str.startswith("FilingDateInstant")]          # 単独提出は合計の文脈が無い → 提出者1の値
    piv = piv.combine_first(one.pivot_table(index="docID", columns="el", values="value", aggfunc="first"))
    code = R[R.el == "SecurityCodeOfIssuer"].groupby("docID").value.first()
    purp = R[R.el == "PurposeOfHolding"].groupby("docID").value.agg(lambda x: " ".join(map(str, x)))
    e = pd.DataFrame({"code": code}).join(piv[[c for c in ["HoldingRatioOfShareCertificatesEtc", "HoldingRatioOfShareCertificatesEtcPerLastReport"] if c in piv]]).join(purp.rename("purpose"))
    e = e.rename(columns={"HoldingRatioOfShareCertificatesEtc": "ratio", "HoldingRatioOfShareCertificatesEtcPerLastReport": "prev"})
    e = e.join(L.set_index("docID")[["filerName", "docTypeCode", "submitDateTime", "withdrawalStatus", "docDescription"]], how="inner")
    e = e[e.withdrawalStatus.astype(str) == "0"] if "withdrawalStatus" in e else e
    e["ratio"] = pd.to_numeric(e.ratio, errors="coerce"); e["prev"] = pd.to_numeric(e.prev, errors="coerce")
    e["is_new"] = e.docDescription.astype(str).str.startswith("大量保有報告書")      # 350は新規・変更の両方（360は訂正）
    e["short_sale"] = e.docDescription.astype(str).str.contains("短期大量譲渡")
    e.loc[e.is_new, "prev"] = 0.0
    e["chg"] = e.ratio - e.prev
    e["code"] = e.code.astype(str).str.strip().str[:4]; e = e[e.code.str.fullmatch(r"[0-9A-Z]{4}")]
    e["ticker"] = e.code + ".T"; e["submit"] = pd.to_datetime(e.submitDateTime)
    e["cat"] = e.purpose.map(purpose_cat)
    e["is_corr"] = e.docDescription.astype(str).str.contains("訂正")
    e = e[~e.is_corr]
    return e.reset_index()
def attach_date(e, trading_days):
    """提出日の『翌営業日』の引け時点で既知とする（=その翌営業日の寄付で売買）。提出時刻による先読みを避ける保守的な扱い"""
    td = pd.DatetimeIndex(sorted(pd.to_datetime(trading_days)))
    pos = td.searchsorted(e.submit.dt.normalize(), side="right")
    e = e[pos < len(td)].copy(); e["date"] = td[pos[pos < len(td)]]
    return e
if __name__ == "__main__":
    e = build(); print(e.shape); print(e.cat.value_counts()); print(e[["ratio", "prev", "chg"]].describe().round(4))
    e.to_parquet(os.path.join(D, "events.parquet"))
