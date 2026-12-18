"""決算・業績修正イベントの特徴量（J-Quants fins/summary）"""
import pandas as pd, numpy as np
def num(s): return pd.to_numeric(s.replace("", np.nan), errors="coerce")
def build_events(f):
    f = f.copy()
    for c in ["OP","NP","Sales","FOP","FNP","FSales","NxFOP","DivAnn","FDivAnn","NxFDivAnn","EPS","FEPS","NCOP","FNCOP"]:
        f[c] = num(f[c])
    f["OPc"] = f.OP.fillna(f.NCOP); f["FOPc"] = f.FOP.fillna(f.FNCOP)
    f["code"] = f.Code.str[:4]; f["dt"] = pd.to_datetime(f.DiscDate)
    f["after_close"] = f.DiscTime.fillna("15:00") >= "15:00"
    f = f.sort_values(["code", "dt", "DiscTime"])
    # 同一会計年度の通期営業利益予想: 直前の値との比較
    f["fy"] = f.CurFYEn
    # FY決算では FOP が空で NxFOP が来期予想 → 来期のFYEn にひもづける
    fyend_next = f.NxtFYEn.where(f.NxtFYEn != "", None)
    f["fc_fy"] = np.where(f.DocType.str.startswith("FY"), fyend_next, f.fy)
    f["fc_op"] = np.where(f.DocType.str.startswith("FY"), num(f.NxFOP).fillna(num(f.NxFNCOP)) if "NxFNCOP" in f else num(f.NxFOP), f.FOPc)
    f["prev_fc_op"] = f.groupby(["code", "fc_fy"]).fc_op.shift(1)
    f["rev_op"] = (f.fc_op - f.prev_fc_op) / f.prev_fc_op.abs()
    # 前年同期比（同じ四半期種別の前年）
    f["per"] = f.CurPerType
    q = f[f.DocType.str.contains("FinancialStatements")].copy()
    q["prev_op"] = q.groupby(["code", "per"]).OPc.shift(1)
    q["yoy_op"] = (q.OPc - q.prev_op) / q.prev_op.abs()
    q["prog"] = q.OPc / q.FOPc   # 通期予想に対する進捗
    f = f.merge(q[["DiscNo", "yoy_op", "prog"]], on="DiscNo", how="left")
    # FY: 来期ガイダンス成長
    f["guide_g"] = np.where(f.DocType.str.startswith("FY"), (f.fc_op - f.OPc) / f.OPc.abs(), np.nan)
    f["div_up"] = (num(f.FDivAnn) > num(f.DivAnn)) | f.DocType.eq("DividendForecastRevision")
    f["is_rev"] = f.DocType.str.contains("EarnForecastRevision")
    return f[["code","dt","DiscTime","after_close","DocType","per","rev_op","yoy_op","prog","guide_g","OPc","FOPc","fc_op","prev_fc_op","is_rev"]]
if __name__ == "__main__":
    f = pd.read_parquet("data/jq_fins_all.parquet"); e = build_events(f); e.to_parquet("data/events.parquet")
    print(e.describe().round(3).to_string()); print(e.is_rev.sum(), (e.rev_op > 0.1).sum())
