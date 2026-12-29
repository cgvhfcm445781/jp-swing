import e7; from e7 import *
def rep(p,nm):
    r=go({},p); print('##',nm,st(r)); 
    if len(r):
        tr=np.concatenate(r.tr.values); print(f"   個別: {len(tr)}件 勝率{(tr>0).mean()*100:.0f}% 平均{tr.mean()*100:+.1f}% 最悪{tr.min()*100:.1f}%"); print(r[['Date','h','ret','mn','n','names']].round(3).to_string())
if __name__=='__main__':
    p=P('data/panel.parquet','2022-03-01','2024-12-31'); rep(p,'JQ 2022-24'); print(p.M.mk_br[p.M.mk_br<.12].round(3).to_string())
    p=P('data/panel.parquet','2025-01-01','2026-12-29'); rep(p,'JQ 2025-26 (未使用期間)'); x=p.M.mk_br['2025':]; print(x[x<.12].round(3).to_string())
